//! Minimal RESP client for the pins shared between tgr instances (the fleet's Redis
//! behind 127.0.0.1:6380). One connection per call: pins are one GET/SET per request,
//! so a pool would add nothing. Any error -> None/false; callers fall back to memory.

use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::OwnedReadHalf;
use tokio::net::TcpStream;

#[derive(Debug, Clone)]
pub struct Redis {
    host: String,
    port: u16,
    db: u32,
    password: Option<String>,
    pub prefix: String,
}

impl Redis {
    pub fn parse(url: &str, password: Option<String>, prefix: String) -> Result<Redis, String> {
        let rest = url
            .strip_prefix("redis://")
            .ok_or_else(|| format!("not a redis:// url: {url}"))?;
        let (hostport, db) = match rest.split_once('/') {
            Some((h, d)) => (h, d.parse::<u32>().unwrap_or(0)),
            None => (rest, 0),
        };
        let (host, port) = match hostport.rsplit_once(':') {
            Some((h, p)) => (
                h.to_string(),
                p.parse::<u16>().map_err(|_| format!("bad port in {url}"))?,
            ),
            None => (hostport.to_string(), 6379),
        };
        if host.is_empty() {
            return Err(format!("bad redis host in {url}"));
        }
        Ok(Redis {
            host,
            port,
            db,
            password,
            prefix,
        })
    }

    async fn conn(
        &self,
    ) -> Result<(BufReader<OwnedReadHalf>, tokio::net::tcp::OwnedWriteHalf), String> {
        let stream = tokio::time::timeout(
            Duration::from_millis(500),
            TcpStream::connect((self.host.as_str(), self.port)),
        )
        .await
        .map_err(|_| "connect timeout".to_string())?
        .map_err(|e| e.to_string())?;
        let (r, mut w) = stream.into_split();
        let mut rd = BufReader::new(r);
        if let Some(pw) = &self.password {
            w.write_all(cmd(&["AUTH", pw]).as_bytes())
                .await
                .map_err(|e| e.to_string())?;
            let _ = read_reply(&mut rd).await?;
        }
        if self.db != 0 {
            w.write_all(cmd(&["SELECT", &self.db.to_string()]).as_bytes())
                .await
                .map_err(|e| e.to_string())?;
            let _ = read_reply(&mut rd).await?;
        }
        Ok((rd, w))
    }

    /// Value for key, or None when missing or on any error.
    pub async fn get(&self, key: &str) -> Option<String> {
        let (mut rd, mut w) = self.conn().await.ok()?;
        w.write_all(cmd(&["GET", key]).as_bytes()).await.ok()?;
        match read_reply(&mut rd).await.ok()? {
            Reply::Bulk(s) => Some(s),
            _ => None,
        }
    }

    /// SETEX in seconds. Returns false on any error.
    pub async fn set_ex(&self, key: &str, secs: u64, value: &str) -> bool {
        let Ok((mut rd, mut w)) = self.conn().await else {
            return false;
        };
        if w.write_all(cmd(&["SETEX", key, &secs.to_string(), value]).as_bytes())
            .await
            .is_err()
        {
            return false;
        }
        matches!(read_reply(&mut rd).await, Ok(Reply::Simple(s)) if s == "OK")
    }

    /// Keys matching `pattern` with their remaining TTL in seconds (SCAN + TTL; best effort,
    /// at most 500 keys). Empty on any error.
    pub async fn scan_ttl(&self, pattern: &str) -> Vec<(String, i64)> {
        let Ok((mut rd, mut w)) = self.conn().await else {
            return Vec::new();
        };
        let mut keys: Vec<String> = Vec::new();
        let mut cursor = "0".to_string();
        for _ in 0..20 {
            if w.write_all(cmd(&["SCAN", &cursor, "MATCH", pattern, "COUNT", "200"]).as_bytes())
                .await
                .is_err()
            {
                return Vec::new();
            }
            let Ok(Some(next)) = read_scan(&mut rd, &mut keys).await else {
                return Vec::new();
            };
            cursor = next;
            if cursor == "0" || keys.len() >= 500 {
                break;
            }
        }
        let mut out = Vec::new();
        for k in keys {
            if w.write_all(cmd(&["TTL", &k]).as_bytes()).await.is_err() {
                break;
            }
            match read_int(&mut rd).await {
                Ok(t) => out.push((k, t)),
                Err(_) => break,
            }
        }
        out
    }

    /// Best-effort delete.
    pub async fn del(&self, key: &str) {
        if let Ok((mut rd, mut w)) = self.conn().await {
            let _ = w.write_all(cmd(&["DEL", key]).as_bytes()).await;
            let _ = read_reply(&mut rd).await;
        }
    }
}

fn cmd(parts: &[&str]) -> String {
    let mut s = format!("*{}\r\n", parts.len());
    for p in parts {
        s.push_str(&format!("${}\r\n{}\r\n", p.len(), p));
    }
    s
}

/// SCAN reply: *2 [ $cursor, *N [ $key ... ] ]. Pushes keys, returns the next cursor.
async fn read_scan(
    rd: &mut BufReader<OwnedReadHalf>,
    keys: &mut Vec<String>,
) -> Result<Option<String>, String> {
    let head = read_line(rd).await?;
    if !head.starts_with('*') {
        return Ok(None);
    }
    let cursor = match read_reply(rd).await? {
        Reply::Bulk(c) => c,
        _ => return Ok(None),
    };
    let arr = read_line(rd).await?;
    let n: i64 = arr
        .trim_start_matches('*')
        .parse()
        .map_err(|_| "bad scan array".to_string())?;
    for _ in 0..n.max(0) {
        if let Reply::Bulk(k) = read_reply(rd).await? {
            keys.push(k);
        }
    }
    Ok(Some(cursor))
}

/// An integer reply (":123").
async fn read_int(rd: &mut BufReader<OwnedReadHalf>) -> Result<i64, String> {
    let line = read_line(rd).await?;
    line.strip_prefix(':')
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("not an integer reply: {line}"))
}

enum Reply {
    Simple(String),
    Bulk(String),
    Nil,
    Other,
}

async fn read_line(rd: &mut BufReader<OwnedReadHalf>) -> Result<String, String> {
    let mut buf = String::new();
    tokio::time::timeout(Duration::from_millis(500), rd.read_line(&mut buf))
        .await
        .map_err(|_| "read timeout".to_string())?
        .map_err(|e| e.to_string())?;
    Ok(buf.trim_end_matches(['\r', '\n']).to_string())
}

async fn read_reply(rd: &mut BufReader<OwnedReadHalf>) -> Result<Reply, String> {
    let line = read_line(rd).await?;
    let mut chars = line.chars();
    let tag = chars.next().ok_or("empty reply")?;
    let rest: String = chars.collect();
    match tag {
        '+' => Ok(Reply::Simple(rest)),
        '-' => Err(rest),
        ':' => Ok(Reply::Other),
        '$' => {
            let n: i64 = rest.parse().map_err(|_| "bad bulk length".to_string())?;
            if n < 0 {
                return Ok(Reply::Nil);
            }
            let mut buf = vec![0u8; n as usize + 2];
            tokio::time::timeout(Duration::from_millis(500), rd.read_exact(&mut buf))
                .await
                .map_err(|_| "read timeout".to_string())?
                .map_err(|e| e.to_string())?;
            buf.truncate(n as usize);
            Ok(Reply::Bulk(String::from_utf8_lossy(&buf).into_owned()))
        }
        _ => Ok(Reply::Other),
    }
}
