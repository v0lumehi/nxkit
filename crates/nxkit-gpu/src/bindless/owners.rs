//! The owner of each element of the texture table, and which textures have an element that holds a resource ID.
//!
//! The clear fold asks whether a texture is published: whether an element of the pool table holds a resource ID of it,
//! so that a shader can read it through the pool. The table has about 1000 elements, and a set of all published textures
//! built for each frame cost more than the plan that asked. This keeps, for each owner texture, the number of elements
//! that hold a resource ID of it. The number changes where an element changes, so a question costs one look.

use nxkit_nvn::resource::TexId;

use crate::fastmap::FastMap;

/// The owner of an element: the texture and the generation of its Metal texture in the store.
pub(crate) type Owner = (TexId, u64);

/// The owners of the elements of the texture table.
#[derive(Default)]
pub(crate) struct Owners {
    /// The owner of each element that the master table holds, and whether the element holds a resource ID (not 0).
    by_id: FastMap<u32, (Owner, bool)>,
    /// For each texture, the number of elements that it owns and that hold a resource ID. No entry is 0.
    held: FastMap<TexId, u32>,
}

impl Owners {
    /// Element `id` belongs to `owner` now. `holds` tells whether its resource ID is not 0.
    pub(crate) fn set(&mut self, id: u32, owner: Owner, holds: bool) {
        if self.by_id.get(&id) == Some(&(owner, holds)) {
            return;
        }
        if let Some(((old, _), true)) = self.by_id.insert(id, (owner, holds)) {
            self.release(old);
        }
        if holds {
            *self.held.entry(owner.0).or_insert(0) += 1;
        }
    }

    /// Element `id` is gone from the table.
    pub(crate) fn remove(&mut self, id: u32) {
        if let Some(((old, _), true)) = self.by_id.remove(&id) {
            self.release(old);
        }
    }

    fn release(&mut self, tex: TexId) {
        if let Some(n) = self.held.get_mut(&tex) {
            *n -= 1;
            if *n == 0 {
                self.held.remove(&tex);
            }
        }
    }

    /// Whether an element of the table holds a resource ID of `tex`.
    pub(crate) fn publishes(&self, tex: TexId) -> bool {
        self.held.contains_key(&tex)
    }

    /// The elements with their owners.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, Owner)> + '_ {
        self.by_id.iter().map(|(id, (owner, _))| (*id, *owner))
    }

    /// The number of elements.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.by_id.len()
    }
}

/// The barrier IDs that are published, for the textures of one frame. `textures` are the textures of the frame and
/// `bid` gives the barrier ID of one (a view has the barrier ID of the texture it aliases). A texture that is not in
/// `textures` has itself as barrier ID.
pub(crate) struct PublishedBids<'a, R> {
    pub(crate) owners: &'a Owners,
    pub(crate) textures: &'a FastMap<TexId, R>,
    pub(crate) bid: fn(&R) -> TexId,
}

impl<R> PublishedBids<'_, R> {
    /// Whether `bid` is published.
    pub(crate) fn holds(&self, bid: TexId) -> bool {
        (self.owners.publishes(bid) && !self.textures.contains_key(&bid))
            || self
                .textures
                .iter()
                .any(|(tex, r)| (self.bid)(r) == bid && self.owners.publishes(*tex))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fastmap::FastSet;

    /// The set that the encoder built for each frame before: the barrier ID of the owner of every element that holds
    /// a resource ID.
    fn full_set(
        table: &FastMap<u32, (Owner, u64)>,
        textures: &FastMap<TexId, TexId>,
    ) -> FastSet<TexId> {
        table
            .values()
            .filter(|(_, resource)| *resource != 0)
            .map(|((tex, _), _)| textures.get(tex).copied().unwrap_or(*tex))
            .collect()
    }

    /// A small generator with a fixed seed: the test is the same in every run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self, below: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % below
        }
    }

    #[test]
    fn the_question_agrees_with_the_full_set_after_any_changes() {
        let mut rng = Rng(7);
        let mut owners = Owners::default();
        // The model: the table as the bindless state holds it (owner and resource ID of each element).
        let mut table: FastMap<u32, (Owner, u64)> = FastMap::default();
        // The textures of the frame with their barrier IDs: 4 to 7 are views of 0 to 3, 8 to 11 are themselves.
        let mut textures: FastMap<TexId, TexId> = FastMap::default();
        for t in 4..8u32 {
            textures.insert(TexId(t), TexId(t - 4));
        }
        for t in 8..12u32 {
            textures.insert(TexId(t), TexId(t));
        }
        for step in 0..4000 {
            let id = rng.next(24) as u32;
            if rng.next(4) == 0 {
                owners.remove(id);
                table.remove(&id);
            } else {
                let owner = (TexId(rng.next(16) as u32), rng.next(2));
                let resource = rng.next(3);
                owners.set(id, owner, resource != 0);
                table.insert(id, (owner, resource));
            }
            let want = full_set(&table, &textures);
            let published = PublishedBids {
                owners: &owners,
                textures: &textures,
                bid: |b| *b,
            };
            for t in 0..18u32 {
                assert_eq!(
                    published.holds(TexId(t)),
                    want.contains(&TexId(t)),
                    "step {step}, barrier ID {t}"
                );
            }
            assert_eq!(owners.len(), table.len());
        }
        for id in 0..24 {
            owners.remove(id);
        }
        assert!(
            owners.held.is_empty(),
            "no count is left when the table is empty"
        );
    }

    #[test]
    fn a_texture_is_published_while_one_of_its_elements_holds_a_resource() {
        let mut owners = Owners::default();
        let (a, b) = (TexId(1), TexId(2));
        owners.set(5, (a, 0), true);
        owners.set(6, (a, 0), true);
        owners.set(7, (b, 0), false);
        assert!(owners.publishes(a));
        assert!(!owners.publishes(b), "its element holds 0");
        owners.remove(5);
        assert!(owners.publishes(a), "element 6 still holds it");
        owners.set(6, (b, 0), true);
        assert!(!owners.publishes(a));
        assert!(owners.publishes(b));
        owners.set(6, (b, 1), true);
        assert!(owners.publishes(b), "a new generation of the same texture");
        owners.set(6, (b, 1), false);
        assert!(!owners.publishes(b));
        assert_eq!(owners.iter().count(), 2);
    }
}
