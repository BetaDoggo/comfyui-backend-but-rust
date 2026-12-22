//! MOSS-TARD artist retrieval in the Qwen3.5 conditioning space.

use crate::st::{Dt, SafeTensors};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::LazyLock;

pub const EMBEDDED: &str = "moss_engrams.weight";
const DIM: usize = crate::qwen35::D;
const TOKENS: usize = 4;
static INLINE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"(?i)<(?:engram|artist):[^<>\n]+>|\(\s*(?:@|by\s+)[^(),\n]*:\s*(?:[0-9]*\.)?[0-9]+\s*\)").unwrap()
});

#[derive(Clone, Debug)]
pub struct Options {
    pub table: Option<PathBuf>,
    pub strength: f32,
    pub blend: bool,
    pub match_by: bool,
    pub match_at: bool,
    pub match_bare: bool,
    pub strip: bool,
    pub threshold: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self { table: None, strength: 1.0, blend: false, match_by: true, match_at: true, match_bare: true, strip: true, threshold: 0.74 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Prefix {
    pub artists: Vec<(usize, f32)>,
    strength: f32,
    blend: bool,
}

impl Prefix {
    pub fn rows(&self) -> usize {
        TOKENS * if self.blend { 1 } else { self.artists.len() }
    }
}

pub(crate) struct Table {
    key: String,
    names: Vec<String>,
    exact: HashMap<String, usize>,
    aliases: HashMap<String, Option<usize>>,
    compact: Vec<String>,
}

fn normalize(text: &str) -> String {
    text.replace("\\(", "(").replace("\\)", ")").replace(['_', '-'], " ")
        .split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn compact(text: &str) -> String {
    text.chars().filter(char::is_ascii_alphanumeric).collect()
}

fn explicit(text: &str) -> Option<(&str, bool)> {
    let (at, rest) = match text.strip_prefix('@') {
        Some(rest) => (true, rest),
        None => {
            let (prefix, rest) = text.split_once(|c: char| c == ':' || c.is_whitespace())?;
            if prefix.eq_ignore_ascii_case("by") || (prefix.eq_ignore_ascii_case("artist") && text.as_bytes().get(prefix.len()) == Some(&b':')) {
                (false, rest.trim_start_matches(':'))
            } else {
                return None;
            }
        }
    };
    Some((rest.trim(), at))
}

impl Table {
    pub fn load(st: &SafeTensors, external: bool) -> Result<Option<Self>> {
        let key = if st.has(EMBEDDED) {
            EMBEDDED
        } else if !external {
            return Ok(None);
        } else {
            [st.metadata.get("engram.tensor_key").map(String::as_str), Some("weight"), Some("engram.weight")]
                .into_iter().flatten().find(|key| st.has(key)).context("MOSS-TARD table has no engram tensor")?
        };
        let vocab = st.metadata.get("vocab_json").context("MOSS-TARD table needs embedded vocab_json")?;
        let vocab: serde_json::Value = serde_json::from_str(vocab).context("MOSS-TARD vocab_json")?;
        let names: Vec<String> = serde_json::from_value(vocab.get("artists").or_else(|| vocab.get("tags")).unwrap_or(&vocab).clone())
            .context("MOSS-TARD artist vocabulary")?;
        let tensor = st.info(key)?;
        if tensor.dtype != Dt::BF16 || tensor.shape != [names.len(), TOKENS, DIM] || names.is_empty() {
            bail!("MOSS-TARD needs BF16 engrams with shape [{}, {TOKENS}, {DIM}]", names.len());
        }
        if st.bytes(key)?.len() != names.len() * TOKENS * DIM * 2 {
            bail!("MOSS-TARD engram tensor byte length does not match its shape");
        }
        Ok(Some(Self::from_names(key, names)))
    }

    fn from_names(key: &str, names: Vec<String>) -> Self {
        let mut exact = HashMap::new();
        let mut aliases = HashMap::new();
        let mut forms = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let name = normalize(explicit(name).map_or(name, |(name, _)| name));
            forms.push(compact(&name));
            exact.entry(name.clone()).or_insert(i);
            if let Some(handle) = name.split_once('(').and_then(|(_, tail)| tail.strip_suffix(')')).map(str::trim) {
                if handle.len() >= 4 {
                    aliases.entry(handle.to_owned()).and_modify(|entry| *entry = None).or_insert(Some(i));
                }
            }
        }
        Self { key: key.into(), names, exact, aliases, compact: forms }
    }

    fn artist(&self, text: &str, prefixed: bool, threshold: f32) -> Option<usize> {
        let name = normalize(text);
        if name.is_empty() || name.len() > 96 {
            return None;
        }
        if !prefixed && BARE_STOPWORDS.lines().any(|tag| tag == name) {
            return None;
        }
        if let Some(i) = self.exact.get(&name).copied().or_else(|| self.aliases.get(&name).copied().flatten()) {
            return Some(i);
        }
        let query = compact(&name);
        if query.len() < 4 {
            return None;
        }
        if let Some(i) = self.compact.iter().position(|candidate| *candidate == query) {
            return Some(i);
        }
        if !prefixed {
            return None;
        }
        // Keep fuzzy matching on explicit artist fields. Compare similarly sized names and require a unique best score.
        let mut best = threshold;
        let mut found = None;
        let mut tied = false;
        for (i, candidate) in self.compact.iter().enumerate() {
            let length = query.len().max(candidate.len());
            if 1.0 - query.len().abs_diff(candidate.len()) as f32 / (length as f32) < best {
                continue;
            }
            let score = 1.0 - edit_distance(query.as_bytes(), candidate.as_bytes()) as f32 / length as f32;
            if score > best || (score == best && found.is_none()) {
                (best, found, tied) = (score, Some(i), false);
            } else if score == best {
                tied = true;
            }
        }
        if tied { None } else { found }
    }

    fn trigger(&self, field: &str, options: &Options) -> Option<(usize, f32)> {
        let field = field.trim();
        let tag = field.strip_prefix("<engram:").or_else(|| field.strip_prefix("<artist:")).and_then(|s| s.strip_suffix('>'));
        let inner = tag.unwrap_or_else(|| field.strip_prefix('(').and_then(|s| s.strip_suffix(')')).unwrap_or(field));
        let (name, weight) = inner.rsplit_once(':').and_then(|(n, w)| w.trim().parse::<f32>().ok()
            .filter(|w| w.is_finite()).map(|w| (n, w))).unwrap_or((inner, 1.0));
        let (name, prefixed, enabled) = match explicit(name.trim()) {
            Some((name, at)) => (name, true, if at { options.match_at } else { options.match_by }),
            None => (name, tag.is_some(), tag.is_some() || options.match_bare),
        };
        if !enabled {
            return None;
        }
        self.artist(name, prefixed, options.threshold).map(|i| (i, weight))
    }

    pub fn resolve(&self, segments: &[(String, f32)], options: &Options) -> (Vec<(String, f32)>, Prefix) {
        let mut prefix = Prefix { artists: Vec::new(), strength: options.strength, blend: options.blend };
        let mut cleaned: Vec<(String, f32)> = Vec::new();
        let mut removed_segment = false;
        for (text, segment_weight) in segments {
            let mut matched = false;
            let mut record = |field: &str| {
                let Some((index, weight)) = self.trigger(field, options) else { return false };
                matched = true;
                let weight = weight * segment_weight;
                if weight.is_finite() && weight > 0.0 && !prefix.artists.iter().any(|(i, _)| *i == index) {
                    prefix.artists.push((index, weight));
                }
                true
            };
            let mut inline = String::new();
            let mut at = 0;
            for m in INLINE.find_iter(text).flatten() {
                if record(m.as_str()) && options.strip {
                    inline.push_str(&text[at..m.start()]);
                    at = m.end();
                }
            }
            inline.push_str(&text[at..]);
            let fields = inline.split([',', '\n']).filter(|field| !record(field) || !options.strip).collect::<Vec<_>>();
            if !matched || !options.strip {
                let mut text = text.clone();
                if removed_segment && cleaned.last().is_some_and(|(p, _)| p.trim_end().ends_with(',')) {
                    text = text.trim_start().trim_start_matches(',').trim_start().to_owned();
                }
                cleaned.push((text, *segment_weight));
                removed_segment = false;
                continue;
            }
            let fields = fields.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect::<Vec<_>>();
            if fields.is_empty() {
                removed_segment = true;
            } else {
                cleaned.push((fields.join(", "), *segment_weight));
                removed_segment = false;
            }
        }
        if removed_segment {
            if let Some((text, _)) = cleaned.last_mut() {
                text.truncate(text.trim_end_matches(|c: char| c == ',' || c.is_whitespace()).len());
            }
        }
        if cleaned.len() != segments.len() {
            if let Some((text, _)) = cleaned.first_mut() {
                *text = text.trim_start_matches(|c: char| c == ',' || c.is_whitespace()).to_owned();
            }
        }
        (cleaned, prefix)
    }

    pub fn vectors(&self, st: &SafeTensors, prefix: &Prefix, text_rows: usize, scale: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        if prefix.artists.is_empty() || prefix.strength == 0.0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let data = st.bytes(&self.key)?;
        let row_bytes = TOKENS * DIM * 2;
        let mut values = Vec::new();
        let mut bias = Vec::new();
        let length_bias = (0.45 * (text_rows as f32 / 64.0).max(1.0).ln()).min(0.85);
        for &(index, weight) in &prefix.artists {
            eprintln!("MOSS-TARD: {} (weight {weight})", self.names[index]);
            values.extend(data[index * row_bytes..][..row_bytes].chunks_exact(2).map(|p| {
                f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16)
            }));
            bias.extend([2.0 * (weight * prefix.strength - 1.0) + length_bias; TOKENS]);
        }
        if prefix.blend && prefix.artists.len() > 1 {
            let denom: f32 = prefix.artists.iter().map(|(_, w)| *w).sum();
            let mut mixed = vec![0.0; TOKENS * DIM];
            let mut norms = [0.0; TOKENS];
            for ((_, weight), artist) in prefix.artists.iter().zip(values.chunks_exact(TOKENS * DIM)) {
                let shares = weight / denom;
                for ((row, target), out) in artist.chunks_exact(DIM).zip(&mut norms).zip(mixed.chunks_exact_mut(DIM)) {
                    *target += shares * norm(row);
                    for (x, &v) in out.iter_mut().zip(row) {
                        *x += shares * v;
                    }
                }
            }
            for (row, target) in mixed.chunks_exact_mut(DIM).zip(norms) {
                let factor = target / norm(row).max(1e-6);
                row.iter_mut().for_each(|x| *x *= factor);
            }
            values = mixed;
            bias = vec![2.0 * (prefix.strength - 1.0) + length_bias; TOKENS];
        }
        if bias.iter().any(|b| !b.is_finite()) {
            bail!("MOSS-TARD artist weights produced a non-finite attention bias");
        }
        values.iter_mut().for_each(|v| *v *= scale);
        Ok((values, bias))
    }
}

fn norm(row: &[f32]) -> f32 {
    row.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn edit_distance(a: &[u8], b: &[u8]) -> usize {
    let mut older = vec![0; b.len() + 1];
    let mut prev = (0..=b.len()).collect::<Vec<_>>();
    let mut row = vec![0; b.len() + 1];
    for (i, &x) in a.iter().enumerate() {
        row[0] = i + 1;
        for (j, &y) in b.iter().enumerate() {
            row[j + 1] = (prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(row[j] + 1);
            if i > 0 && j > 0 && x == b[j - 1] && y == a[i - 1] {
                row[j + 1] = row[j + 1].min(older[j - 1] + 1);
            }
        }
        std::mem::swap(&mut older, &mut prev);
        std::mem::swap(&mut prev, &mut row);
    }
    prev[b.len()]
}

// Common tags excluded from bare artist matching by the upstream tokenizer.
/*
MIT License

Copyright (c) 2026 GumGum10 / lylogummy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
const BARE_STOPWORDS: &str = "1girl
2girls
3girls
1boy
2boys
solo
smile
blush
wink
grin
posing
pose
v
masterpiece
best quality
absurdres
highres
newest
white background
simple background
grey background
black background
blue sky
sky
cloud
water
fire
ice
wind
rain
snow
moon
sun
star
night
day
sunset
morning
beach
ocean
forest
tree
flower
rose
lily
sakura
cherry
apple
peach
lemon
orange
milk
tea
coffee
cake
candy
chocolate
strawberry
food
cup
book
chair
bed
window
shirt
white shirt
long white shirt
long shirt
dress
skirt
shorts
pants
jacket
coat
hoodie
sweater
vest
apron
kimono
bikini
swimsuit
leotard
bodysuit
lingerie
panties
bra
underwear
socks
thighhighs
pantyhose
kneehighs
boots
shoes
sandals
gloves
hat
bow
ribbon
choker
collar
necklace
earrings
glasses
sunglasses
mask
scarf
cape
armor
sword
gun
weapon
wings
tail
horns
halo
ears
cat
dog
fox
wolf
bunny
rabbit
bear
bird
fish
maid
witch
angel
demon
elf
vampire
nurse
knight
ninja
samurai
blue
red
green
pink
purple
black
white
gold
silver
grey
gray
brown
blonde
yellow
aqua
cyan
magenta
dark
light
shadow
nude
nsfw
sfw
yuri
yaoi
bara
chibi
sketch
lineart
monochrome
greyscale
watercolor
portrait
full body
upper body
cowboy shot
close-up
from behind
from side
from above
from below
looking at viewer
open mouth
closed eyes
closed mouth
long hair
short hair
medium hair
very long hair
twintails
ponytail
braid
bangs
ahoge
sidelocks
blue eyes
red eyes
green eyes
yellow eyes
purple eyes
brown eyes
black hair
blonde hair
brown hair
blue hair
pink hair
white hair
silver hair
red hair
green hair
purple hair
orange hair
grey hair
genshin
genshin impact
touhou
hololive
blue archive
arknights
fate
azur lane
nikke
pokemon
vocaloid
honkai
honkai star rail
zenless zone zero
miku
hatsune miku
furina
hu tao
ganyu
raiden
raiden shogun
asuka
rei
rin
rem
ram
saber
alice
sakuya
reimu
marisa
style
artist
official
original
comic
manga
anime
photo
3d
dragon
tomato
qr code
qrcode
tulip
circle
ketchup
takoyaki
nightcap
magnet
maneki-neko
manekineko
fish boy
distortion
hanetsuki
artist name
artist request
artist logo
artist collaboration
taco
barbarian
watering
toy block
flippers
koala
asacoco
2010
november
plum
plank
nightmare
spice
michiyuki
maze";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_artist_fields_leave_scene_text_and_weight_in_the_cache_key() {
        let names = vec!["by wlop".into(), "by mika pikazo".into(), "by forest".into()];
        let table = Table::from_names(EMBEDDED, names);
        let segments = vec![("forest, lighthouse (@wlop:0.75), by mika pikzao, @wlop".into(), 1.0)];
        let (text, prefix) = table.resolve(&segments, &Options::default());
        assert_eq!(text, vec![("forest, lighthouse".into(), 1.0)]);
        assert_eq!(prefix.artists, [(0, 0.75), (1, 1.0)]);
        assert_eq!(prefix.rows(), 8);
        let (_, blended) = table.resolve(&segments, &Options { blend: true, ..Default::default() });
        assert_ne!(prefix, blended);
        assert_eq!(blended.rows(), 4);

        let split = vec![("forest, ".into(), 1.0), ("@wlop".into(), 0.75), (", lighthouse".into(), 1.0)];
        let (text, weighted) = table.resolve(&split, &Options::default());
        assert_eq!(text.iter().map(|(s, _)| s.as_str()).collect::<String>(), "forest, lighthouse");
        assert_eq!(weighted.artists, [(0, 0.75)]);
    }
}
