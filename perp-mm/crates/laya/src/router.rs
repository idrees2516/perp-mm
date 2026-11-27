//! The schema router — Laya's request routing, distilled.
//!
//! Laya routes each request to a checkpoint per request language /
//! question schema, and its batch API groups requests by schema so
//! forward passes are shared. Our market domain collapses checkpoints
//! to one distilled "mm" checkpoint (one encoder), so the router's job
//! here is exactly the second half: **map each question to its head and
//! group same-schema requests so one state encoding serves every
//! question of a request** (and a batch of requests encodes each
//! distinct state once).

use crate::heads::Head;
use crate::types::{Kind, Question, Request};

/// Routing decision record (what the router chose — surfaced in the UI).
#[derive(Clone, Debug)]
pub struct RouteInfo {
    /// Head index the question resolved to.
    pub head: usize,
    /// Schema signature: kind + K + label-set FNV hash.
    pub schema: u64,
}

/// Router over the registered heads.
pub struct Router {
    /// Number of checkpoints the deployment exposes (ours: 1, the
    /// distilled "mm" checkpoint — Laya ships english/multilingual; a
    /// single-family market domain needs one).
    pub checkpoints: usize,
}

impl Router {
    pub const fn new() -> Router {
        Router { checkpoints: 1 }
    }

    /// Route one question to its head index.
    pub fn route(&self, heads: &[Head], qid: &str) -> Option<usize> {
        heads.iter().position(|h| h.q.id == qid)
    }

    /// Schema signature of a question (kind + K + labels hash).
    pub fn schema(q: &Question) -> u64 {
        let labels = q.labels.concat();
        let mut h = crate::encoder::fnv1a(q.id.as_bytes());
        h ^= crate::encoder::fnv1a(format!("{:?}", q.kind).as_bytes());
        h ^= crate::encoder::fnv1a(labels.as_bytes());
        h ^= q.k() as u64;
        h
    }

    /// Group the questions of a request by schema — questions sharing a
    /// schema (e.g. several bool heads) share the same head shape, which
    /// is what lets `predict_batch` amortize work. Returns head indices
    /// in the request's question order plus the distinct schemas.
    pub fn group(&self, heads: &[Head], req: &Request) -> (Vec<RouteInfo>, Vec<u64>) {
        let mut routes = Vec::with_capacity(req.questions.len());
        let mut schemas = Vec::new();
        for q in &req.questions {
            let head = self.route(heads, q.id);
            let schema = Self::schema(q);
            if let Some(hi) = head {
                routes.push(RouteInfo { head: hi, schema });
                if !schemas.contains(&schema) {
                    schemas.push(schema);
                }
            }
        }
        (routes, schemas)
    }

    /// Group a batch of requests by their schema sets — batches whose
    /// requests share a schema keep one encoding pass per distinct
    /// state (Laya's `predict_batch` sharing semantics).
    pub fn batch_groups(&self, heads: &[Head], reqs: &[Request]) -> Vec<(u64, Vec<usize>)> {
        let mut out: Vec<(u64, Vec<usize>)> = Vec::new();
        for (i, req) in reqs.iter().enumerate() {
            let (_, schemas) = self.group(heads, req);
            for s in schemas {
                if let Some(e) = out.iter_mut().find(|(es, _)| *es == s) {
                    e.1.push(i);
                } else {
                    out.push((s, vec![i]));
                }
            }
        }
        out
    }

    /// The dominant question kind of a request (for latency attribution
    /// in the panel: which schema drove this pass).
    pub fn dominant_kind(&self, heads: &[Head], req: &Request) -> Option<Kind> {
        let (routes, _) = self.group(heads, req);
        routes.first().map(|r| heads[r.head].q.kind)
    }
}
