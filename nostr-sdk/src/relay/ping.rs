#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
use tokio::sync::RwLock;

#[derive(Debug)]
#[cfg(not(target_arch = "wasm32"))]
pub(super) struct PingTracker {
    sent_at: RwLock<Instant>,
    last_nonce: AtomicU64,
    replied: AtomicBool,
}

#[derive(Debug, Default)]
#[cfg(target_arch = "wasm32")]
pub(super) struct PingTracker {}

#[cfg(not(target_arch = "wasm32"))]
impl Default for PingTracker {
    fn default() -> Self {
        Self {
            sent_at: RwLock::new(Instant::now()),
            last_nonce: AtomicU64::new(0),
            replied: AtomicBool::new(false),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl PingTracker {
    /// Get sent at
    #[inline]
    pub async fn sent_at(&self) -> Instant {
        *self.sent_at.read().await
    }

    /// Last nonce
    #[inline]
    pub fn last_nonce(&self) -> u64 {
        self.last_nonce.load(Ordering::SeqCst)
    }

    /// Replied
    #[inline]
    pub fn replied(&self) -> bool {
        self.replied.load(Ordering::SeqCst)
    }

    pub(super) async fn just_sent(&self) {
        let mut sent_at = self.sent_at.write().await;
        *sent_at = Instant::now();
    }

    #[inline]
    pub(super) fn set_last_nonce(&self, nonce: u64) {
        self.last_nonce.store(nonce, Ordering::SeqCst)
    }

    #[inline]
    pub(super) fn set_replied(&self, replied: bool) {
        self.replied.store(replied, Ordering::SeqCst);
    }
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "local-relay"))]
mod beat_tests {
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use async_wsocket::futures_util::{SinkExt, StreamExt};
    use async_wsocket::native::{self, Message};
    use tokio::net::TcpListener;

    use crate::relay::{Relay, RelayOptions, RelayStatus};

    /// A relay that notes when it is pinged.
    async fn serve() -> (String, Arc<Mutex<Vec<Instant>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let pings = Arc::new(Mutex::new(Vec::new()));
        let seen = pings.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let mut ws = native::accept_async(stream).await.unwrap();
                while let Some(Ok(msg)) = ws.next().await {
                    if matches!(msg, Message::Ping(_)) {
                        seen.lock().unwrap().push(Instant::now());
                        ws.flush().await.ok();
                    }
                }
            }
        });
        (url, pings)
    }

    async fn connected(url: &str) -> Relay {
        let relay = Relay::builder(url.parse().unwrap())
            .opts(RelayOptions::default().reconnect(false))
            .build();
        relay
            .try_connect()
            .timeout(Duration::from_secs(2))
            .await
            .unwrap();
        relay
    }

    #[tokio::test]
    async fn relays_connected_apart_are_pinged_together() {
        let (a, a_pings) = serve().await;
        let (b, b_pings) = serve().await;
        let first = connected(&a).await;
        tokio::time::sleep(Duration::from_millis(370)).await;
        let second = connected(&b).await;
        tokio::time::sleep(Duration::from_millis(4200)).await;

        // Each is pinged on connecting; from then on both are on the beat.
        let a = a_pings.lock().unwrap()[1..].to_vec();
        let b = b_pings.lock().unwrap()[1..].to_vec();
        assert!(a.len() >= 3 && b.len() >= 3, "{} {}", a.len(), b.len());
        for at in &b {
            assert!(a.iter().any(|x| x.max(at).duration_since(*x.min(at)) < Duration::from_millis(100)));
        }
        assert_eq!(first.status(), RelayStatus::Connected);
        assert_eq!(second.status(), RelayStatus::Connected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_ping_tracker_sent() {
        let tracker = PingTracker::default();
        let before = tracker.sent_at().await;
        tracker.just_sent().await;
        let after = tracker.sent_at().await;
        assert!(after >= before);
    }

    #[test]
    fn test_ping_tracker_last_nonce() {
        let tracker = PingTracker::default();
        tracker.set_last_nonce(42);
        assert_eq!(tracker.last_nonce(), 42);
    }

    #[test]
    fn test_ping_tracker_replied() {
        let tracker = PingTracker::default();
        tracker.set_replied(true);
        assert!(tracker.replied());
    }
}
