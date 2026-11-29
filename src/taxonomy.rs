use anyhow::{Result, bail, ensure};
use std::collections::BTreeMap;

pub const RANKS: &[u8] = b"dkpcofg";
pub type Lineage = [Option<String>; 7];

pub fn parse(header: &str) -> Result<Lineage> {
    let (_, rest) = header
        .split_once(";tax=")
        .ok_or_else(|| anyhow::anyhow!("missing ;tax= annotation"))?;
    ensure!(!rest.contains(";tax="), "multiple tax= annotations");
    let tax = rest.split(';').next().unwrap();
    let mut lineage: Lineage = Default::default();
    let mut previous = None;
    for item in tax.split(',') {
        // A trailing or doubled comma is an empty field. Real databases have
        // them -- five records in EUKARYOME ITS v2.1, out of 1.88 million --
        // and rejecting the file over one costs a ten-minute index build.
        if item.is_empty() {
            continue;
        }
        let bytes = item.as_bytes();
        ensure!(
            bytes.len() >= 2 && bytes[1] == b':',
            "invalid rank annotation {item:?}"
        );
        let rank = b"dkpcofgst"
            .iter()
            .position(|r| *r == bytes[0])
            .ok_or_else(|| anyhow::anyhow!("unknown rank in {item:?}"))?;
        ensure!(
            previous.is_none_or(|p| rank > p),
            "ranks must be unique and ordered"
        );
        previous = Some(rank);
        let name = &item[2..];
        ensure!(
            !name.chars().any(char::is_control),
            "invalid taxon name {name:?}"
        );
        // `c:` states that the class is unknown, which is exactly the missing
        // rank this format already represents. It is an annotation, not an
        // error: the lineage may still continue to an annotated lower rank.
        if rank < 7 && !name.trim().is_empty() {
            lineage[rank] = Some(name.to_owned());
        }
    }
    if lineage.iter().all(Option::is_none) {
        bail!("at least one rank through genus is required");
    }
    Ok(lineage)
}

#[derive(Clone, Debug)]
pub struct Node {
    pub parent: u32,
    pub rank: u8,
    pub name: String,
}

pub struct TreeBuilder {
    pub nodes: Vec<Node>,
    lookup: BTreeMap<(u32, u8, String), u32>,
}
impl Default for TreeBuilder {
    fn default() -> Self {
        Self {
            nodes: vec![Node {
                parent: 0,
                rank: 255,
                name: String::new(),
            }],
            lookup: BTreeMap::new(),
        }
    }
}
impl TreeBuilder {
    /// Rebuild from an already-interned node list, as the curation survey cache
    /// stores it. The name lookup is left empty: a restored tree is finished,
    /// and inserting into it would mint duplicate nodes rather than reuse them.
    pub fn restore(nodes: Vec<Node>) -> Self {
        Self {
            nodes,
            lookup: BTreeMap::new(),
        }
    }
    pub fn insert(&mut self, lineage: Lineage) -> Result<u32> {
        let mut parent = 0;
        for (rank, name) in lineage.into_iter().enumerate() {
            let name = name.unwrap_or_default();
            let key = (parent, rank as u8, name.clone());
            parent = if let Some(&id) = self.lookup.get(&key) {
                id
            } else {
                let id = u32::try_from(self.nodes.len())?;
                self.nodes.push(Node {
                    parent,
                    rank: rank as u8,
                    name,
                });
                self.lookup.insert(key, id);
                id
            };
        }
        Ok(parent)
    }
}
