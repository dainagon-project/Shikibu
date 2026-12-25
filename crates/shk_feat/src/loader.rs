//! 学習用バッチのローダー（§S3.2・§S3.3）。
//!
//! 局面の並びは読み係が1か所で決め、特徴抽出だけを作業係が並列に行う。
//! 呼び出し側は、バッチに付けた番号の順に並べ直して返すので、並びは num_threads に依らない。
//!
//! ```text
//! [コピー係] --cache_dir へ先読み--> [読み係：順に読んで、シャッフル] --40バイトの束-->
//!     [作業係 × num_threads：特徴抽出] --番号つき--> [呼び出し側：番号順に並べ直す]
//! ```
//!
//! 再開：バッチを返すたびに、そのバッチを切り出した時点の読み位置（ファイル番号・バイト位置・
//! 乱数の状態）を覚えておく。`state()` はその位置を返し、`resume_state` でそこから読み直す。
//! シャッフルなしなら、読み位置の先が次の局面なので続きは完全に一致する。
//! シャッフルありなら、シャッフル用のバッファに残っていた局面は失うが、重複はしない。

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::fs::{self, File};
use std::io::{BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::dl;
use crate::feature;
use crate::position;
use crate::psv::{self, REC};

/// 読み解けないレコードや指し手の無いレコードだけが続いたとき、この件数を超えたら止める（M11.1）。
const DRY_LIMIT: u64 = 1_000_000;
use crate::raypair;
use crate::rng::Rng;

/// コピーしたファイルの名前の接頭辞。cache_dir の中で、この接頭辞のファイルだけを消す。
const CACHE_PREFIX: &str = "shk_cache_";
/// 1局面の特徴数の目安（作業領域と出力の確保に使う）
/// 1 視点あたりの特徴の数の見込み（作業領域の大きさ。足りなければ伸びるが、伸ばすたびに写しが起きる）。
/// RayPair は盤上の駒と持ち駒、隣接する駒の対で 1 視点 160 前後、HalfKP・HalfKA 系は 40 前後。
fn feats_per_pos(version: u8) -> usize {
    match version {
        0 | 1 => 192,
        12 | 13 => 224,
        _ => 48,
    }
}
/// 条件変数を待つ間隔（停止の合図を取りこぼさないため）。
const POLL: Duration = Duration::from_millis(50);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait_timeout(g, POLL).unwrap_or_else(PoisonError::into_inner).0
}

/// 読み位置。`offset` は `file` の中で、次に読むレコードのバイト位置。
#[derive(Clone, Copy, Debug)]
struct Cursor {
    file: usize,
    offset: u64,
    /// シャッフル用の乱数の状態
    rng: u64,
}

/// 読み係から作業係へ渡す、番号つきの束。
struct Work {
    seq: u64,
    cursor: Cursor,
    /// `Ok(None)` は終わり、`Err` は読み込みの失敗。
    raw: Result<Option<Vec<u8>>, String>,
}

/// 作業係の出力の形（M11）。`Features` は従来の nn.EmbeddingBag の形、`Dl` は詰めた局面（dl.rs）。
#[derive(Clone, Copy)]
enum Output {
    /// 特徴の版と、番号の型（true なら int32。既定は int64）
    Features(u8, bool),
    Dl { fmt: dl::Fmt, require_move: bool },
}

/// 読んだ・使えた・理由別に飛ばした件数（作業係が更新する。Python からは `LoaderStats` で読む）。
#[derive(Default)]
pub struct Stats {
    processed: AtomicU64,
    kept: AtomicU64,
    reasons: [AtomicU64; 3],
}

/// `BatchLoader.stats()` の戻り値。`__next__` の間も、別のスレッドから読める（M11.1）。
#[pyclass(module = "shikibu_feat")]
pub struct LoaderStats {
    inner: Arc<Stats>,
}

#[pymethods]
impl LoaderStats {
    /// 今までの件数の dict：processed（読んだ）・kept（使えた）・unreadable・result_range・no_move。
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("processed", self.inner.processed.load(Ordering::Relaxed))?;
        d.set_item("kept", self.inner.kept.load(Ordering::Relaxed))?;
        for (name, a) in dl::SKIP_NAMES.iter().zip(self.inner.reasons.iter()) {
            d.set_item(*name, a.load(Ordering::Relaxed))?;
        }
        Ok(d)
    }
}

/// 1 レコードの大きさ（PSV 40・hcpe 38）。
fn record_len(output: Output) -> usize {
    match output {
        Output::Features(..) => REC,
        Output::Dl { fmt: dl::Fmt::Hcpe, .. } => position::HCPE_BYTES,
        Output::Dl { fmt: dl::Fmt::Psv, .. } => REC,
    }
}

/// 1 バッチぶんの作業の結果（出力の形による）。
enum Batch {
    Features(Features<i64>),
    Features32(Features<i32>),
    Dl(dl::DlBatch),
}

impl Batch {
    fn is_empty(&self) -> bool {
        match self {
            Batch::Features(f) => f.is_empty(),
            Batch::Features32(f) => f.is_empty(),
            Batch::Dl(b) => b.is_empty(),
        }
    }
}

/// 作業係から呼び出し側へ返す、番号つきの結果。
struct Done {
    seq: u64,
    cursor: Cursor,
    /// `Ok(None)` は終わり。
    body: Result<Option<Batch>, String>,
    /// このバッチで飛ばしたレコードの数（M8.1）。理由別（`dl::Skip`）
    skipped: [u64; 3],
    /// このバッチで読んだレコードの数
    n_records: u64,
}

/// 特徴の番号の型（int64 か int32）。nn.EmbeddingBag はどちらも受け取る（番号と区切りは同じ型）。
pub(crate) trait Idx: Copy + numpy::Element + Into<i64> {
    fn from_usize(v: usize) -> Self;
}

impl Idx for i64 {
    #[inline]
    fn from_usize(v: usize) -> Self {
        v as i64
    }
}

impl Idx for i32 {
    #[inline]
    fn from_usize(v: usize) -> Self {
        v as i32
    }
}

/// 1バッチぶんの出力（nn.EmbeddingBag の形式、§S3.3）。番号と区切りの型は `I`（既定は int64）。
pub(crate) struct Features<I: Idx> {
    pub(crate) stm_idx: Vec<I>,
    stm_off: Vec<I>,
    pub(crate) nstm_idx: Vec<I>,
    nstm_off: Vec<I>,
    score: Vec<f32>,
    result: Vec<f32>,
    /// 手番側・相手側の玉のマス（2 個ずつ。バッチの "kings"）
    kings: Vec<i64>,
}

impl<I: Idx> Features<I> {
    /// 局面が 1 つも無い（このバッチの全部を飛ばした）。
    fn is_empty(&self) -> bool {
        self.score.is_empty()
    }
}

/// 1 バッチの特徴。読み解けないレコードと game_result が −1〜1 の外のレコードは飛ばし、飛ばした数を返す（M8.1）。
pub(crate) fn features_of<I: Idx>(raw: &[u8], version: u8) -> Result<(Features<I>, u64), String> {
    let n = raw.len() / REC;
    let per_pos = feats_per_pos(version);
    let mut f = Features {
        stm_idx: Vec::with_capacity(n * per_pos),
        stm_off: Vec::with_capacity(n),
        nstm_idx: Vec::with_capacity(n * per_pos),
        nstm_off: Vec::with_capacity(n),
        score: Vec::with_capacity(n),
        result: Vec::with_capacity(n),
        kings: Vec::with_capacity(2 * n),
    };
    let mut buf: Vec<u32> = Vec::with_capacity(per_pos);
    // 局面の駒の一覧（RayPair の版だけ。両視点で使い回す）
    let with_pieces = feature::uses_pieces(version);
    let mut skipped = 0u64;
    for rec in raw.chunks_exact(REC) {
        let (pos, score, _, _, result) = match position::decode_psv(rec) {
            Ok(v) => v,
            Err(_) => {
                skipped += 1;
                continue;
            }
        };
        if !(-1..=1).contains(&result) {
            skipped += 1;
            continue;
        }
        let stm = pos.stm;
        let nstm = 1 - stm;
        // 局面の駒の一覧は両視点で使い回す
        let pieces = with_pieces.then(|| raypair::Pieces::new(&pos));
        f.stm_off.push(I::from_usize(f.stm_idx.len()));
        feature::side_features(&pos, pieces.as_ref(), stm, version, &mut buf)?;
        f.stm_idx.extend(buf.iter().map(|&i| I::from_usize(i as usize)));
        f.nstm_off.push(I::from_usize(f.nstm_idx.len()));
        feature::side_features(&pos, pieces.as_ref(), nstm, version, &mut buf)?;
        f.nstm_idx.extend(buf.iter().map(|&i| I::from_usize(i as usize)));
        f.score.push(score as f32);
        f.result.push((result as f32 + 1.0) * 0.5);
        let (king_stm, king_nstm) = feature::king_squares(&pos)?;
        f.kings.push(king_stm as i64);
        f.kings.push(king_nstm as i64);
    }
    Ok((f, skipped))
}

// ---------- コピー係（cache_dir への先読み） ----------

struct CacheState {
    /// 予約済みのファイル数（コピー中・コピー済みで未読・読んでいる最中のもの）
    in_use: usize,
    /// コピーが済んで、まだ開かれていないファイルの番号（昇順）
    ready: VecDeque<usize>,
    error: Option<String>,
    stop: bool,
}

/// 1ファイルのコピーの記録（`cache_stats` で返す）。
struct CopyStat {
    file: String,
    bytes: u64,
    seconds: f64,
}

struct CacheHub {
    dir: PathBuf,
    /// 同時にあってよいファイル数（max_cached + 1）
    cap: usize,
    state: Mutex<CacheState>,
    cv: Condvar,
    /// コピーしたファイルごとの記録（コピーが済んだ順）
    stats: Mutex<Vec<CopyStat>>,
    /// コピーの失敗（やり直しの前に記録する）
    events: Mutex<Vec<CopyEvent>>,
}

/// コピーの失敗の記録（`cache_events` で返す）。
struct CopyEvent {
    file: String,
    attempt: u32,
    error: String,
}

/// 1 ファイルのコピーの試行の上限（失敗したら、理由を記録してやり直す）。
const COPY_ATTEMPTS: u32 = 3;

impl CacheHub {
    fn new(dir: PathBuf, cap: usize) -> Self {
        CacheHub {
            dir,
            cap,
            state: Mutex::new(CacheState {
                in_use: 0,
                ready: VecDeque::new(),
                error: None,
                stop: false,
            }),
            cv: Condvar::new(),
            stats: Mutex::new(Vec::new()),
            events: Mutex::new(Vec::new()),
        }
    }

    fn file_name(idx: usize, src: &Path) -> String {
        let base = src
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        format!("{CACHE_PREFIX}{idx:06}_{base}")
    }

    /// 読み終えたファイルの枠を空ける。
    fn release(&self) {
        lock(&self.state).in_use -= 1;
        self.cv.notify_all();
    }

    fn stop(&self) {
        lock(&self.state).stop = true;
        self.cv.notify_all();
    }
}

/// ファイルを `first` から順に cache_dir へコピーする。枠（max_cached + 1）が空くまで待つ。
fn copy_ahead(paths: Arc<Vec<PathBuf>>, first: usize, hub: Arc<CacheHub>) {
    for idx in first..paths.len() {
        {
            let mut st = lock(&hub.state);
            while !st.stop && st.in_use >= hub.cap {
                st = wait(&hub.cv, st);
            }
            if st.stop {
                return;
            }
            st.in_use += 1;
        }
        let name = CacheHub::file_name(idx, &paths[idx]);
        let dst = hub.dir.join(&name);
        // 途中のファイルは .part の名前で作り、揃ってから本名にする
        let part = hub.dir.join(format!("{name}.part"));
        let started = Instant::now();
        let mut res = Err(std::io::Error::other("コピーを試していない"));
        for attempt in 1..=COPY_ATTEMPTS {
            res = fs::copy(&paths[idx], &part).and_then(|n| fs::rename(&part, &dst).map(|_| n));
            match &res {
                Ok(_) => break,
                Err(e) => {
                    lock(&hub.events).push(CopyEvent {
                        file: paths[idx].display().to_string(),
                        attempt,
                        error: e.to_string(),
                    });
                    let _ = fs::remove_file(&part);
                    if attempt < COPY_ATTEMPTS {
                        thread::sleep(Duration::from_secs(2));
                    }
                }
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        let mut st = lock(&hub.state);
        match res {
            Ok(bytes) => {
                let file = paths[idx]
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                lock(&hub.stats).push(CopyStat { file, bytes, seconds });
                st.ready.push_back(idx)
            }
            Err(e) => st.error = Some(format!("{}: コピー失敗: {e}", paths[idx].display())),
        }
        hub.cv.notify_all();
        if st.error.is_some() {
            return;
        }
    }
}

/// `idx` のコピーが揃うまで待ち、読む順番を受け取る。
fn wait_for_copy(hub: &CacheHub, idx: usize) -> Result<(), String> {
    let mut st = lock(&hub.state);
    loop {
        if let Some(e) = &st.error {
            return Err(e.clone());
        }
        if st.stop {
            return Err("ローダーが止められた".into());
        }
        if st.ready.front() == Some(&idx) {
            st.ready.pop_front();
            return Ok(());
        }
        st = wait(&hub.cv, st);
    }
}

// ---------- 読み係 ----------

/// ファイルを順に開き、1 レコードずつ返す（大きさは PSV 40・hcpe 38）。
struct Source {
    paths: Arc<Vec<PathBuf>>,
    cache: Option<Arc<CacheHub>>,
    /// 1 レコードの大きさ
    rec: usize,
    file: usize,
    offset: u64,
    reader: Option<BufReader<File>>,
    /// 開いているコピーのパス（読み終えたら消して枠を空ける）
    copied: Option<PathBuf>,
}

impl Source {
    fn new(paths: Arc<Vec<PathBuf>>, cache: Option<Arc<CacheHub>>, start: Cursor, rec: usize) -> Self {
        Source {
            paths,
            cache,
            rec,
            file: start.file,
            offset: start.offset,
            reader: None,
            copied: None,
        }
    }

    fn open(&mut self) -> Result<(), String> {
        let path = match &self.cache {
            Some(hub) => {
                wait_for_copy(hub, self.file)?;
                let p = hub.dir.join(CacheHub::file_name(self.file, &self.paths[self.file]));
                self.copied = Some(p.clone());
                p
            }
            None => self.paths[self.file].clone(),
        };
        let mut f = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        f.seek(SeekFrom::Start(self.offset))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        self.reader = Some(BufReader::with_capacity(1 << 20, f));
        Ok(())
    }

    fn close_file(&mut self) {
        self.reader = None;
        if let Some(p) = self.copied.take() {
            let _ = fs::remove_file(&p);
            if let Some(hub) = &self.cache {
                hub.release();
            }
        }
    }

    /// 次のレコードを返す。全ファイルを読み終えたら `None`。
    fn next(&mut self) -> Result<Option<[u8; REC]>, String> {
        loop {
            if self.file >= self.paths.len() {
                return Ok(None);
            }
            if self.reader.is_none() {
                self.open()?;
            }
            let reader = self.reader.as_mut().expect("直前に開いた");
            let mut rec = [0u8; REC];
            let n = psv::read_full(reader, &mut rec[..self.rec])
                .map_err(|e| format!("{}: {e}", self.paths[self.file].display()))?;
            match n {
                n if n == self.rec => {
                    self.offset += self.rec as u64;
                    return Ok(Some(rec));
                }
                0 => {
                    self.close_file();
                    self.file += 1;
                    self.offset = 0;
                }
                _ => {
                    return Err(format!(
                        "{}: 末尾が40バイトの倍数でない",
                        self.paths[self.file].display()
                    ))
                }
            }
        }
    }

    fn cursor(&self, rng: &Rng) -> Cursor {
        Cursor {
            file: self.file,
            offset: self.offset,
            rng: rng.state(),
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        self.close_file();
    }
}

/// シャッフル用のバッファ（`shuffle` 件）から1件選んで返す。`shuffle == 0` ならそのまま返す。
fn next_record(
    src: &mut Source,
    pool: &mut Vec<[u8; REC]>,
    rng: &mut Rng,
    shuffle: usize,
) -> Result<Option<[u8; REC]>, String> {
    if shuffle == 0 {
        return src.next();
    }
    while pool.len() < shuffle {
        match src.next()? {
            Some(rec) => pool.push(rec),
            None => break,
        }
    }
    if pool.is_empty() {
        return Ok(None);
    }
    let i = rng.below(pool.len());
    Ok(Some(pool.swap_remove(i)))
}

/// 作業係へバッチを渡す。枠（credit）が空くまで待つ。受け手が消えていたら `false`。
fn emit(credit: &Receiver<()>, work: &Sender<Work>, seq: u64, cursor: Cursor, data: Vec<u8>) -> bool {
    credit.recv().is_ok()
        && work
            .send(Work {
                seq,
                cursor,
                raw: Ok(Some(data)),
            })
            .is_ok()
}

fn produce(
    paths: Arc<Vec<PathBuf>>,
    cache: Option<Arc<CacheHub>>,
    start: Cursor,
    batch_size: usize,
    shuffle: usize,
    warm: usize,
    rec_len: usize,
    credit: Receiver<()>,
    work: Sender<Work>,
) {
    let mut src = Source::new(paths, cache, start, rec_len);
    let mut rng = Rng::from_state(start.rng);
    let mut pool: Vec<[u8; REC]> = Vec::with_capacity(shuffle);
    let mut raw: Vec<u8> = Vec::with_capacity(batch_size * rec_len);
    let mut seq = 0u64;
    // バッファの目標の大きさ。warm > 0 なら warm から始めて、バッチを出すたびに batch_size ずつ shuffle まで増やす（M9）
    let mut target = if warm > 0 { warm } else { shuffle };
    loop {
        match next_record(&mut src, &mut pool, &mut rng, target) {
            Ok(Some(rec)) => {
                raw.extend_from_slice(&rec[..rec_len]);
                if raw.len() == batch_size * rec_len {
                    let data = std::mem::replace(&mut raw, Vec::with_capacity(batch_size * rec_len));
                    if !emit(&credit, &work, seq, src.cursor(&rng), data) {
                        return;
                    }
                    seq += 1;
                    if target < shuffle {
                        target = (target + batch_size).min(shuffle);
                    }
                }
            }
            Ok(None) => {
                if !raw.is_empty() {
                    if !emit(&credit, &work, seq, src.cursor(&rng), raw) {
                        return;
                    }
                    seq += 1;
                }
                let _ = work.send(Work {
                    seq,
                    cursor: src.cursor(&rng),
                    raw: Ok(None),
                });
                return;
            }
            Err(msg) => {
                let _ = work.send(Work {
                    seq,
                    cursor: src.cursor(&rng),
                    raw: Err(msg),
                });
                return;
            }
        }
    }
}

// ---------- 作業係 ----------

fn work_loop(output: Output, rx: Arc<Mutex<Receiver<Work>>>, done: Sender<Done>, stats: Arc<Stats>) {
    loop {
        let w = match lock(&rx).recv() {
            Ok(w) => w,
            Err(_) => return,
        };
        let n_records = match &w.raw {
            Ok(Some(raw)) => (raw.len() / record_len(output)) as u64,
            _ => 0,
        };
        let (body, skipped) = match w.raw {
            Ok(Some(raw)) => match output {
                Output::Features(version, false) => match features_of::<i64>(&raw, version) {
                    Ok((f, skipped)) => (Ok(Some(Batch::Features(f))), [skipped, 0, 0]),
                    Err(msg) => (Err(msg), [0; 3]),
                },
                Output::Features(version, true) => match features_of::<i32>(&raw, version) {
                    Ok((f, skipped)) => (Ok(Some(Batch::Features32(f))), [skipped, 0, 0]),
                    Err(msg) => (Err(msg), [0; 3]),
                },
                Output::Dl { fmt, require_move } => {
                    let (b, skipped) = dl::dl_of(&raw, fmt, require_move);
                    (Ok(Some(Batch::Dl(b))), skipped)
                }
            },
            Ok(None) => (Ok(None), [0; 3]),
            Err(msg) => (Err(msg), [0; 3]),
        };
        stats.processed.fetch_add(n_records, Ordering::Relaxed);
        for (a, n) in stats.reasons.iter().zip(skipped.iter()) {
            a.fetch_add(*n, Ordering::Relaxed);
        }
        if let Ok(Some(b)) = &body {
            let kept = match b {
                Batch::Features(f) => f.score.len() as u64,
                Batch::Features32(f) => f.score.len() as u64,
                Batch::Dl(d) => d.len() as u64,
            };
            stats.kept.fetch_add(kept, Ordering::Relaxed);
        }
        if done
            .send(Done {
                seq: w.seq,
                cursor: w.cursor,
                body,
                skipped,
                n_records,
            })
            .is_err()
        {
            return;
        }
    }
}

// ---------- 呼び出し側（Python へ渡す） ----------

fn clear_cache(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            if e.file_name().to_string_lossy().starts_with(CACHE_PREFIX) {
                let _ = fs::remove_file(e.path());
            }
        }
    }
}

fn parse_state(d: &Bound<'_, PyDict>, n_files: usize) -> PyResult<Cursor> {
    let get = |key: &str| -> PyResult<u64> {
        d.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("resume_state に {key} がない")))?
            .extract::<u64>()
    };
    if let Some(n) = d.get_item("n_files")? {
        if n.extract::<usize>()? != n_files {
            return Err(PyValueError::new_err("resume_state とファイル数が違う"));
        }
    }
    Ok(Cursor {
        file: get("file")? as usize,
        offset: get("offset")?,
        rng: get("rng")?,
    })
}

fn to_dict<'py>(py: Python<'py>, b: Batch) -> PyResult<Bound<'py, PyDict>> {
    match b {
        Batch::Features(f) => features_to_dict(py, f),
        Batch::Features32(f) => features_to_dict(py, f),
        Batch::Dl(b) => dl_to_dict(py, b),
    }
}

/// DL 形式の dict（M11）。"board" uint8 (n, 81)、"hands" uint8 (n, 14)、"check" uint8 (n,)、
/// "move" int64 (n,)（2187 の番号）、"score" float32 (n,)、"result" float32 (n,)。
fn dl_to_dict<'py>(py: Python<'py>, b: dl::DlBatch) -> PyResult<Bound<'py, PyDict>> {
    let n = b.len();
    let d = PyDict::new(py);
    d.set_item("board", numpy::PyArray1::from_vec(py, b.board).reshape([n, 81])?)?;
    d.set_item("hands", numpy::PyArray1::from_vec(py, b.hands).reshape([n, 14])?)?;
    d.set_item("check", b.check.into_pyarray(py))?;
    d.set_item("move", b.moves.into_pyarray(py))?;
    d.set_item("score", b.score.into_pyarray(py))?;
    d.set_item("result", b.result.into_pyarray(py))?;
    Ok(d)
}

fn features_to_dict<'py, I: Idx>(py: Python<'py>, f: Features<I>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("stm_indices", f.stm_idx.into_pyarray(py))?;
    d.set_item("stm_offsets", f.stm_off.into_pyarray(py))?;
    d.set_item("nstm_indices", f.nstm_idx.into_pyarray(py))?;
    d.set_item("nstm_offsets", f.nstm_off.into_pyarray(py))?;
    d.set_item("score", f.score.into_pyarray(py))?;
    d.set_item("result", f.result.into_pyarray(py))?;
    let n = f.kings.len() / 2;
    d.set_item("kings", numpy::PyArray1::from_vec(py, f.kings).reshape([n, 2])?)?;
    Ok(d)
}

/// 学習用バッチのイテレータ。全ファイルを1周したら終わる。
#[pyclass(module = "shikibu_feat")]
pub struct BatchLoader {
    n_files: usize,
    result_rx: Mutex<Receiver<Done>>,
    /// 枠を返すための送信側。Drop で閉じて、読み係を止める。
    credit_tx: Option<Sender<()>>,
    pending: BTreeMap<u64, Done>,
    next_seq: u64,
    /// 直前に返したバッチの直後の位置
    cursor: Cursor,
    finished: bool,
    cache: Option<Arc<CacheHub>>,
    threads: Vec<JoinHandle<()>>,
    /// このローダーで飛ばしたレコードの数（M8.1）
    n_skipped: u64,
    /// 理由別の飛ばした数（`dl::Skip` の順。M11.1）
    n_reasons: [u64; 3],
    /// 作業係が更新する件数（`stats()` で読む）
    stats: Arc<Stats>,
    /// キャッシュのコピーの失敗・やり直しの記録（`cache_events()`）
    cache_events_store: Option<Arc<CacheHub>>,
    /// 使えるレコードが無いまま読んだ件数（`DRY_LIMIT` を超えたら止める。M11.1）
    dry: u64,
}

#[pymethods]
impl BatchLoader {
    #[new]
    #[pyo3(signature = (paths, batch_size, version, shuffle_buffer=0, seed=0, num_threads=1,
                        cache_dir=None, max_cached=3, resume_state=None, shuffle_warm=0, output="features",
                        fmt="psv", require_move=true, index_dtype="int64"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        paths: Vec<String>,
        batch_size: usize,
        version: i64,
        shuffle_buffer: usize,
        seed: u64,
        num_threads: usize,
        cache_dir: Option<String>,
        max_cached: usize,
        resume_state: Option<Bound<'_, PyDict>>,
        shuffle_warm: usize,
        output: &str,
        fmt: &str,
        require_move: bool,
        index_dtype: &str,
    ) -> PyResult<Self> {
        // 特徴の番号と区切りの型："int64"（既定。従来どおり）か "int32"（半分の大きさ。学習器が使う）
        let idx32 = match index_dtype {
            "int64" => false,
            "int32" => true,
            _ => return Err(PyValueError::new_err(format!("index_dtype は \"int64\" か \"int32\": {index_dtype}"))),
        };
        // fmt = "psv"（既定）か "hcpe"（M11.1。output="dl" のときだけ）
        let fmt = match fmt {
            "psv" => dl::Fmt::Psv,
            "hcpe" => dl::Fmt::Hcpe,
            _ => return Err(PyValueError::new_err(format!("fmt は \"psv\" か \"hcpe\": {fmt}"))),
        };
        // output = "features"（既定。従来どおり）か "dl"（M11。version は使わない）
        let output = match output {
            "features" => {
                if fmt != dl::Fmt::Psv {
                    return Err(PyValueError::new_err("output = \"features\" は fmt = \"psv\" だけ"));
                }
                Output::Features(crate::check_version(version)?, idx32)
            }
            "dl" => Output::Dl { fmt, require_move },
            _ => return Err(PyValueError::new_err(format!("output は \"features\" か \"dl\": {output}"))),
        };
        let rec_len = record_len(output);
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size は1以上"));
        }
        if shuffle_warm > shuffle_buffer {
            return Err(PyValueError::new_err("shuffle_warm は shuffle_buffer 以下（0 なら従来どおり）"));
        }
        if num_threads == 0 {
            return Err(PyValueError::new_err("num_threads は1以上"));
        }
        if cache_dir.is_some() && max_cached == 0 {
            return Err(PyValueError::new_err("max_cached は1以上"));
        }
        let mut sizes = Vec::with_capacity(paths.len());
        for p in &paths {
            sizes.push(psv::checked_size_n(p, rec_len).map_err(PyValueError::new_err)?);
        }
        let paths: Arc<Vec<PathBuf>> = Arc::new(paths.iter().map(PathBuf::from).collect());
        let n_files = paths.len();

        let start = match &resume_state {
            None => Cursor {
                file: 0,
                offset: 0,
                rng: Rng::new(seed).state(),
            },
            Some(d) => parse_state(d, n_files)?,
        };
        if start.file > n_files || start.offset % rec_len as u64 != 0 {
            return Err(PyValueError::new_err("resume_state の位置が不正"));
        }
        if start.file < n_files && start.offset > sizes[start.file] {
            return Err(PyValueError::new_err("resume_state の位置がファイルの外"));
        }

        let cache = match cache_dir {
            Some(dir) => {
                let dir = PathBuf::from(dir);
                fs::create_dir_all(&dir).map_err(|e| PyValueError::new_err(e.to_string()))?;
                clear_cache(&dir);
                Some(Arc::new(CacheHub::new(dir, max_cached + 1)))
            }
            None => None,
        };

        // 作業係への枠は 2 × num_threads + 2 個。未回収のバッチがこれを超えないようにする。
        let (work_tx, work_rx) = mpsc::channel::<Work>();
        let (done_tx, done_rx) = mpsc::channel::<Done>();
        let (credit_tx, credit_rx) = mpsc::channel::<()>();
        for _ in 0..(2 * num_threads + 2) {
            let _ = credit_tx.send(());
        }
        let work_rx = Arc::new(Mutex::new(work_rx));
        let stats = Arc::new(Stats::default());
        let mut threads = Vec::new();
        if let Some(hub) = &cache {
            let (p, h) = (paths.clone(), hub.clone());
            threads.push(thread::spawn(move || copy_ahead(p, start.file, h)));
        }
        {
            let (p, c) = (paths.clone(), cache.clone());
            threads.push(thread::spawn(move || {
                produce(p, c, start, batch_size, shuffle_buffer, shuffle_warm, rec_len, credit_rx, work_tx)
            }));
        }
        for _ in 0..num_threads {
            let (rx, tx) = (work_rx.clone(), done_tx.clone());
            let st = stats.clone();
            threads.push(thread::spawn(move || work_loop(output, rx, tx, st)));
        }

        let cache_events_store = cache.clone();
        Ok(BatchLoader {
            n_files,
            result_rx: Mutex::new(done_rx),
            credit_tx: Some(credit_tx),
            pending: BTreeMap::new(),
            next_seq: 0,
            cursor: start,
            finished: false,
            cache,
            threads,
            n_skipped: 0,
            n_reasons: [0; 3],
            dry: 0,
            stats: stats.clone(),
            cache_events_store,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// `cache_dir` へのコピーの記録。ファイルごとに `{"file", "bytes", "seconds", "mb_per_s"}` の dict を
    /// コピーが済んだ順に返す（MB は 10⁶ バイト）。`cache_dir` を指定していなければ空のリスト。
    fn cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        if let Some(hub) = &self.cache {
            for s in lock(&hub.stats).iter() {
                let d = PyDict::new(py);
                d.set_item("file", &s.file)?;
                d.set_item("bytes", s.bytes)?;
                d.set_item("seconds", s.seconds)?;
                d.set_item("mb_per_s", s.bytes as f64 / 1e6 / s.seconds.max(1e-9))?;
                list.append(d)?;
            }
        }
        Ok(list)
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.finished {
            return Ok(None);
        }
        loop {
            // 番号の順に取り出す（作業係の終わる順は問わない）
            let done = loop {
                if let Some(d) = self.pending.remove(&self.next_seq) {
                    break d;
                }
                let rx = &self.result_rx;
                match py.allow_threads(|| lock(rx).recv()) {
                    Ok(d) => {
                        self.pending.insert(d.seq, d);
                    }
                    Err(_) => {
                        self.finished = true;
                        return Err(PyRuntimeError::new_err("ローダーの作業が途中で止まった"));
                    }
                }
            };
            self.next_seq += 1;
            match done.body {
                Err(msg) => {
                    self.finished = true;
                    return Err(PyRuntimeError::new_err(msg));
                }
                Ok(None) => {
                    self.cursor = done.cursor;
                    self.finished = true;
                    return Ok(None);
                }
                Ok(Some(f)) => {
                    self.cursor = done.cursor;
                    self.n_skipped += done.skipped.iter().sum::<u64>();
                    for (total, n) in self.n_reasons.iter_mut().zip(done.skipped.iter()) {
                        *total += n;
                    }
                    if let Some(tx) = &self.credit_tx {
                        let _ = tx.send(());
                    }
                    // 全部を飛ばしたバッチは返さず、次のバッチへ進む（枠は返してある）。
                    // 使えないレコードが続きすぎたら止める（M11.1）：全部捨てて永遠に待つのを防ぐ
                    if f.is_empty() {
                        self.dry += done.n_records;
                        if self.dry > DRY_LIMIT {
                            self.finished = true;
                            let [u, r, m] = self.n_reasons;
                            return Err(PyRuntimeError::new_err(format!(
                                "使えるレコードが {DRY_LIMIT} 件を超えて続けて無かった（読み解けない {u} 件・勝敗の範囲外 {r} 件・指し手なし {m} 件）。データの形式（PSV か hcpe）と、指し手の有無を確かめてください"
                            )));
                        }
                        continue;
                    }
                    self.dry = 0;
                    return Ok(Some(to_dict(py, f)?));
                }
            }
        }
    }

    /// このローダーで読み解けずに飛ばしたレコードの数（作ってからの合計、M8.1）。
    fn skipped(&self) -> u64 {
        self.n_skipped
    }

    /// 件数を読むためのハンドル。`__next__` の最中でも、別のスレッドから `snapshot()` が呼べる（M11.1）。
    fn stats(&self) -> LoaderStats {
        LoaderStats { inner: self.stats.clone() }
    }

    /// キャッシュのコピーの失敗とやり直しの記録（dict のリスト：file・attempt・error）（M11.1）。
    fn cache_events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        if let Some(hub) = &self.cache_events_store {
            for e in lock(&hub.events).iter() {
                let d = PyDict::new(py);
                d.set_item("file", &e.file)?;
                d.set_item("attempt", e.attempt)?;
                d.set_item("error", &e.error)?;
                list.append(d)?;
            }
        }
        Ok(list)
    }

    /// 飛ばしたレコードを理由別に数える dict（"unreadable"・"result_range"・"no_move"）（M11.1）。
    fn skip_reasons<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, n) in dl::SKIP_NAMES.iter().zip(self.n_reasons.iter()) {
            d.set_item(*name, *n)?;
        }
        Ok(d)
    }

    /// 直前に返したバッチの直後の位置。JSON にできる dict で、`resume_state` に渡せる。
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("file", self.cursor.file)?;
        d.set_item("offset", self.cursor.offset)?;
        d.set_item("rng", self.cursor.rng)?;
        d.set_item("n_files", self.n_files)?;
        Ok(d)
    }
}

impl Drop for BatchLoader {
    fn drop(&mut self) {
        if let Some(hub) = &self.cache {
            hub.stop();
        }
        // 枠の送信側を閉じると、読み係が待ちをやめて終わる。その後に作業係も終わる。
        drop(self.credit_tx.take());
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
        if let Some(hub) = &self.cache {
            clear_cache(&hub.dir);
        }
    }
}
