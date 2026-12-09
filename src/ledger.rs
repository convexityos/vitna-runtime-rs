use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::features::RequestFeatures;
use crate::telemetry::TelemetryRecorder;
use crate::virtual_keys::VirtualKeyStore;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LedgerRow {
    pub at: String,
    pub model: String,
    pub units: u64,
    pub lane: Option<String>,
    pub sku: Option<String>,
    pub provider: Option<String>,
    pub via: Option<String>,
    pub decision: Option<String>,
    pub policy: Option<String>,
    pub policy_age_seconds: Option<i64>,
    pub routed: bool,
    pub serve: String,
    pub shadow_rule: Option<String>,
    pub shadow_sku: Option<String>,
    pub sellers: Option<Vec<String>>,
    pub cohort: Option<u32>,
    pub outcome: String,
    pub status: Option<u16>,
    pub latency_ms: u64,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
    pub cache_write_5m_tokens: Option<u64>,
    pub cache_write_1h_tokens: Option<u64>,
    pub request_id: Option<String>,
    pub agent_id: Option<String>,
    pub run_id: Option<String>,
    pub error: Option<String>,
    // Text-free structured routing metadata (counts and decision reasons only, never prompt/completion text).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_class: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub difficulty: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stickiness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_reasons: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<RequestFeatures>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LedgerStatus {
    pub path: Option<String>,
    pub written: u64,
    pub failed: u64,
    pub last_error: Option<String>,
}

struct FileSink {
    path: PathBuf,
    file: Option<File>,
    written: u64,
    failed: u64,
    last_error: Option<String>,
}

impl FileSink {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            file: None,
            written: 0,
            failed: 0,
            last_error: None,
        }
    }

    fn write_line(&mut self, line: &str) {
        if self.file.is_none() {
            if let Some(parent) = self.path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            match OpenOptions::new().create(true).append(true).open(&self.path) {
                Ok(f) => self.file = Some(f),
                Err(e) => {
                    self.failed += 1;
                    self.last_error = Some(e.to_string());
                    return;
                }
            }
        }
        if let Some(f) = self.file.as_mut() {
            let mut buf = Vec::with_capacity(line.len() + 1);
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
            if let Err(e) = f.write_all(&buf) {
                self.failed += 1;
                self.last_error = Some(e.to_string());
                self.file = None;
            } else {
                self.written += 1;
            }
        }
    }
}

struct DailySink {
    dir: PathBuf,
    current_day: Option<String>,
    file: Option<File>,
}

impl DailySink {
    fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            current_day: None,
            file: None,
        }
    }

    fn write_line(&mut self, day: &str, line: &str) {
        if self.current_day.as_deref() != Some(day) || self.file.is_none() {
            let _ = fs::create_dir_all(&self.dir);
            let path = self.dir.join(format!("{day}.jsonl"));
            match OpenOptions::new().create(true).append(true).open(&path) {
                Ok(f) => {
                    self.file = Some(f);
                    self.current_day = Some(day.to_string());
                }
                Err(_) => {
                    self.file = None;
                    return;
                }
            }
        }
        if let Some(f) = self.file.as_mut() {
            let mut buf = Vec::with_capacity(line.len() + 1);
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
            let _ = f.write_all(&buf);
        }
    }
}

/// Append-only text-free JSONL ledger writer supporting `VITNA_LEDGER` and
/// optional daily rotation under `VITNA_ROUTE_DATA_DIR/ledger/YYYY-MM-DD.jsonl`.
pub struct LedgerWriter {
    primary: Option<Mutex<FileSink>>,
    daily: Option<Mutex<DailySink>>,
    virtual_keys: Option<Arc<VirtualKeyStore>>,
    telemetry: Option<Arc<TelemetryRecorder>>,
}

impl LedgerWriter {
    pub fn new(ledger_path: Option<PathBuf>, daily_dir: Option<PathBuf>) -> Self {
        Self::new_with_hooks(ledger_path, daily_dir, None, None)
    }

    pub fn new_with_virtual_keys(
        ledger_path: Option<PathBuf>,
        daily_dir: Option<PathBuf>,
        virtual_keys: Option<Arc<VirtualKeyStore>>,
    ) -> Self {
        Self::new_with_hooks(ledger_path, daily_dir, virtual_keys, None)
    }

    pub fn new_with_hooks(
        ledger_path: Option<PathBuf>,
        daily_dir: Option<PathBuf>,
        virtual_keys: Option<Arc<VirtualKeyStore>>,
        telemetry: Option<Arc<TelemetryRecorder>>,
    ) -> Self {
        Self {
            primary: ledger_path.map(|p| Mutex::new(FileSink::new(p))),
            daily: daily_dir.map(|d| Mutex::new(DailySink::new(d))),
            virtual_keys,
            telemetry,
        }
    }

    pub fn write(&self, row: &LedgerRow) {
        if let Some(vk) = &self.virtual_keys {
            vk.record_ledger_row(row);
        }
        if let Some(tel) = &self.telemetry {
            tel.record_ledger_row(row);
        }
        if self.primary.is_none() && self.daily.is_none() {
            return;
        }
        let Ok(line) = serde_json::to_string(row) else {
            return;
        };
        if let Some(sink) = &self.primary {
            let mut guard = sink.lock().expect("ledger mutex");
            guard.write_line(&line);
        }
        if let Some(daily) = &self.daily {
            let day = if row.at.len() >= 10 {
                &row.at[..10]
            } else {
                "unknown"
            };
            let mut guard = daily.lock().expect("daily ledger mutex");
            guard.write_line(day, &line);
        }
    }

    pub fn status(&self) -> LedgerStatus {
        match &self.primary {
            Some(sink) => {
                let guard = sink.lock().expect("ledger mutex");
                LedgerStatus {
                    path: Some(guard.path.display().to_string()),
                    written: guard.written,
                    failed: guard.failed,
                    last_error: guard.last_error.clone(),
                }
            }
            None => LedgerStatus {
                path: None,
                written: 0,
                failed: 0,
                last_error: None,
            },
        }
    }

    pub fn ensure_path_creatable(path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create ledger directory {}: {e}", parent.display()))?;
            }
        }
        Ok(())
    }
}
