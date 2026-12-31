// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The calls that arrive: how many, from where, how much data, how long until the last byte. Never what they carry.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Instant;

use axum::body::{Body, Bytes, HttpBody};
use http_body::{Frame, SizeHint};
use serde::Serialize;
use serde_json::{json, Value};

use crate::state::{lock, unix_now};

/// Seconds of a step of the history, and how many steps are kept: the same as the speed of the engine.
const STEP: u64 = 5;
const STEPS: u64 = 60;
const LAST: usize = 200;

/// What the pages ask for on their own every few seconds would hide the rest.
const OWN: [&str; 6] = ["/admin/api/state", "/admin/api/logs", "/session", "/{file}", "/health", "/metrics"];

#[derive(Clone, Debug, Default, Serialize)]
pub struct Call {
    pub time: u64,
    pub from: String,
    pub method: String,
    /// The route and not the address, which may hold names.
    pub route: String,
    pub status: u16,
    pub ms: u64,
    pub received: u64,
    pub sent: u64,
}

#[derive(Clone, Copy, Default)]
struct Step {
    slot: u64,
    calls: u64,
    refused: u64,
    received: u64,
    sent: u64,
}

#[derive(Default)]
struct Inner {
    steps: VecDeque<Step>,
    last: VecDeque<Call>,
    open: usize,
}

impl Inner {
    fn step(&mut self) -> &mut Step {
        let slot = unix_now() / STEP;
        if self.steps.back().is_none_or(|s| s.slot != slot) {
            if self.steps.len() >= STEPS as usize {
                self.steps.pop_front();
            }
            self.steps.push_back(Step { slot, ..Step::default() });
        }
        let last = self.steps.len() - 1;
        &mut self.steps[last]
    }
}

#[derive(Clone, Default)]
pub struct Network(Arc<Mutex<Inner>>);

impl Network {
    /// A call has arrived; nothing for those the pages make on their own.
    pub fn arrived(&self, from: String, method: &str, route: &str) -> Option<Arc<Open>> {
        if OWN.contains(&route) {
            return None;
        }
        let mut g = lock(&self.0);
        g.step().calls += 1;
        g.open += 1;
        let call = Call { time: unix_now(), from, method: method.into(), route: route.into(), ..Call::default() };
        Some(Arc::new(Open { network: self.clone(), call: Mutex::new(call), clock: Instant::now() }))
    }

    pub fn report(&self, last: usize) -> Value {
        let now = unix_now() / STEP;
        let g = lock(&self.0);
        let mut steps = vec![Step::default(); STEPS as usize];
        for s in &g.steps {
            if let Some(i) = (s.slot + STEPS - 1).checked_sub(now).filter(|i| *i < STEPS) {
                steps[i as usize] = *s;
            }
        }
        let each = |f: fn(&Step) -> u64| steps.iter().map(f).collect::<Vec<_>>();
        json!({
            "step_seconds": STEP, "open": g.open,
            "calls": each(|s| s.calls), "refused": each(|s| s.refused), "received": each(|s| s.received), "sent": each(|s| s.sent),
            "last": g.last.iter().rev().take(last).collect::<Vec<_>>(),
        })
    }
}

/// One call until its last byte has left, or the other side has gone.
pub struct Open {
    network: Network,
    call: Mutex<Call>,
    clock: Instant,
}

impl Open {
    pub fn answered(&self, status: u16) {
        lock(&self.call).status = status;
        if status >= 400 {
            lock(&self.network.0).step().refused += 1;
        }
    }

    /// Counts the bytes of a body while it passes.
    pub fn count(self: &Arc<Self>, body: Body, sent: bool) -> Body {
        Body::new(Counted { body, sent, call: self.clone() })
    }

    fn bytes(&self, n: u64, sent: bool) {
        let mut call = lock(&self.call);
        let mut g = lock(&self.network.0);
        let step = g.step();
        let (total, now) = if sent { (&mut call.sent, &mut step.sent) } else { (&mut call.received, &mut step.received) };
        *total += n;
        *now += n;
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        let mut call = std::mem::take(&mut *lock(&self.call));
        call.ms = self.clock.elapsed().as_millis() as u64;
        let mut g = lock(&self.network.0);
        g.open = g.open.saturating_sub(1);
        if g.last.len() >= LAST {
            g.last.pop_front();
        }
        g.last.push_back(call);
    }
}

struct Counted {
    body: Body,
    sent: bool,
    call: Arc<Open>,
}

impl HttpBody for Counted {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(cx);
        if let Poll::Ready(Some(Ok(f))) = &frame {
            if let Some(data) = f.data_ref() {
                self.call.bytes(data.len() as u64, self.sent);
            }
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn calls_are_counted_until_the_last_byte() {
        let n = Network::default();
        assert!(n.arrived("::1".into(), "GET", "/admin/api/state").is_none());
        let open = n.arrived("10.0.0.7".into(), "POST", "/v1/chat/completions").unwrap();
        let (asked, answer) = (open.count(Body::from("abc"), false), open.count(Body::from("hello"), true));
        assert_eq!(answer.size_hint().exact(), Some(5), "the length is still known");
        open.answered(429);
        drop(open);
        axum::body::to_bytes(asked, 100).await.unwrap();
        assert_eq!(n.report(10)["open"], 1);
        axum::body::to_bytes(answer, 100).await.unwrap();
        let r = n.report(10);
        assert_eq!((&r["open"], &r["last"][0]["received"], &r["last"][0]["sent"], &r["last"][0]["status"]), (&json!(0), &json!(3), &json!(5), &json!(429)));
        assert_eq!(r["calls"].as_array().unwrap().iter().filter_map(Value::as_u64).sum::<u64>(), 1);
    }
}
