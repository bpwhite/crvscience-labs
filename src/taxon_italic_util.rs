//! Universal Taxonomic Binomial & Standalone Genus Italicization Engine (`taxon_italic_util`).
//!
//! Ensures species binomials (full and abbreviated, e.g. `Rhipicephalus appendiculatus`,
//! `R. sanguineus`, `Nuttalliella namaqua`) and standalone genus names (including before
//! `spp.`, `sp.`, `cf.`, `aff.`, or `-like` — keeping those suffixes roman) are rendered in
//! italics across HTML (`<em>...</em>`), LaTeX (`\textit{...}`), and SVG XML
//! (`<tspan font-style="italic">...</tspan>`).
//!
//! Higher taxonomic ranks (order, family, subfamily, clade names ending in `-idae`, `-inae`,
//! `-oidea`, `-iformes`, `-ales`, `-mycota`, `-phyta`, plus study-supplied families/clade
//! groups), author initials (`B. P. White`), URLs, DOIs, accessions (`XR_0128...`, `B_T012`),
//! and existing `<em>`, `<i>`, `<code>`, `<pre>`, `<script>`, `<style>`, `<svg>`, `<a>` blocks
//! are preserved untouched.

use crate::supermatrix_audit_util::DeclarativeStudyConfig;
use crate::supervisor::SupervisorRunManifest;
use crate::supervisor_study::{DetailedPopsetSkyline, MultiCompartmentStudyReport};
use std::collections::{BTreeMap, BTreeSet};

const HIGHER_RANK_SUFFIXES: &[&str] = &[
    "idae", "inae", "oidea", "iformes", "ales", "mycota", "phyta", "phylum", "ini",
];

const DEFAULT_EXCLUDED_HIGHER_RANKS: &[&str] = &[
    "Order", "Family", "Subfamily", "Superfamily", "Class", "Subclass", "Phylum", "Subphylum",
    "Kingdom", "Domain", "Genus", "Species", "Subspecies", "Clade", "Group", "Complex", "Panel",
    "Table", "Figure", "Node", "Epoch", "Cohort", "Section", "Sector", "Outgroup", "Outgroups",
    "Prostriata", "Metastriata", "Ixodida", "Ixodoidea", "Acari", "Acariformes",
    "Parasitiformes", "Mesostigmata", "Arthropoda", "Chelicerata", "Arachnida", "Insecta",
    "Mammalia", "Vertebrata", "Chordata", "Mollusca", "Nematoda", "Annelida", "Eukaryota",
    "Bacteria", "Archaea", "Metazoa", "Bilateria", "Deuterostomia", "Protostomia", "Cetacea",
    "Odontoceti", "Mysticeti", "Hemiptera", "Aphidoidea", "Aphididae", "Ostariophysi",
    "Chondrichthyes", "Elasmobranchii", "Diptera", "Coleoptera", "Lepidoptera", "Hymenoptera",
    "Hominini", "Hominidae", "Primates", "Rodentia", "Carnivora", "Ungulata", "Sauropsida",
    "Synapsida", "Amniota", "Tetrapoda", "Nautiloidea", "Cephalopoda", "Gastropoda", "Bivalvia",
    "Holarctic", "Palaearctic", "Palearctic", "Nearctic", "Neotropical", "Afrotropical",
    "Australasian", "Pantropical", "Cosmopolitan", "Paleozoic", "Mesozoic", "Cenozoic",
    "Quaternary", "Carboniferous", "Permian", "Triassic", "Jurassic", "Cretaceous", "Paleogene",
    "Eocene", "Oligocene", "Miocene", "Pliocene", "Pleistocene", "Holocene", "Eemian",
    "GenBank", "RefSeq", "Gnomon", "ModelTest", "Partitioned", "Concatenated", "Bayesian",
    "Goldman", "Yang", "Kabsch", "Patterson", "Tajima", "Brandes", "Thorne", "Kishino",
    "Katoh", "Folmer", "Unaligned", "Aligned", "Nuclear", "Mitochondrial", "Salivary",
    "Functional", "Regional", "National", "Table", "Alpha", "Beta", "Gamma", "Delta",
    "Upper", "Lower", "Dual", "Single", "Multi", "Core", "Base", "Crown", "Stem", "Root",
    "Native", "Rust", "Engine", "Preprint", "Discovery", "Dataset", "Validation", "Science",
    "Labs", "White", "Mans", "Paesen", "Beati", "Klompen", "Duron", "Roversi", "Sangamnatdej",
    "Hoang", "Drummond", "Mirarab", "Grimaldi", "Nuttall", "Stuart", "Adams", "Harlos",
];

const EXCLUDED_EPITHETS: &[&str] = &[
    "spp", "sp", "cf", "aff", "subsp", "var", "sensu", "lat", "str", "and", "the", "for", "nor",
    "but", "yet", "plus", "with", "from", "into", "onto", "that", "this", "these", "those",
    "only", "both", "each", "like", "clade", "clades", "tick", "ticks", "mite", "mites",
    "group", "groups", "complex", "sorting", "backbone", "artifact", "mitochondrial", "nuclear",
    "frequently", "relative", "salivary", "genome", "genomes", "species", "lineage", "lineages",
    "family", "families", "order", "genus", "genera", "strain", "strains", "isolate", "isolates",
    "sample", "samples", "sequence", "sequences", "locus", "loci", "gene", "genes", "tree",
    "trees", "node", "nodes", "branch", "branches", "rate", "rates", "clock", "clocks",
    "protein", "proteins", "lipid", "lipocalin", "lipocalins", "channel", "receptor", "enzyme",
    "region", "regions", "domain", "domains", "pocket", "pockets", "site", "sites", "loop",
    "loops", "stem", "crown", "root", "basal", "derived", "sister", "outgroup", "ingroup",
    "versus", "vs", "between", "among", "across", "during", "within", "without", "under",
    "over", "after", "before", "about", "above", "below", "near", "here", "there", "where",
    "when", "while", "whereas", "which", "whose", "been", "were", "have", "has", "had", "was",
    "are", "not", "can", "may", "will", "all", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "high", "low", "new", "old", "big", "small", "fast",
    "slow", "deep", "shallow", "hard", "soft", "long", "short", "wide", "narrow", "dense",
    "sparse", "ancient", "modern", "recent", "early", "late", "mid", "middle", "upper", "lower",
    "northern", "southern", "eastern", "western", "central", "global", "local", "total", "mean",
    "median", "range", "ratio", "score", "index", "model", "models", "matrix", "network",
    "panel", "table", "figure", "study", "paper", "report", "data", "result", "results",
    "method", "methods", "analysis", "analyses", "test", "tests", "check", "audit", "control",
    "controls", "error", "bias", "skew", "shift", "loss", "gain", "copy", "type", "form",
    "forms", "role", "roles", "host", "hosts", "blood", "meal", "iron", "heme", "bird", "birds",
    "deer", "dog", "dogs", "bat", "bats", "cow", "cattle", "rodent", "rodents", "mammal",
    "mammals", "reptile", "reptiles", "avian", "bovine", "canine", "burrow", "forest", "field",
    "steppe", "grassland", "tropical", "boreal", "temperate", "arid", "rapid", "prolonged",
    "feeding", "questing", "hunter", "ambush", "nidicolous", "obligate", "parasitic",
    "symbiotic", "endosymbiont", "symbiont", "symbionts", "rearranged", "ancestral", "parallel",
    "coding", "noncoding", "transcript", "transcripts", "isoform", "isoforms", "paralog",
    "paralogs", "ortholog", "orthologs", "allele", "alleles", "haplotype", "haplotypes",
    "cluster", "clusters", "cohort", "cohorts", "population", "populations", "skyline",
    "skylines", "akirin", "calreticulin", "ferritin", "subolesin", "histamine", "serotonin",
    "acetylcholinesterase", "methyltransferase", "chromosomal", "cytosolic", "secreted",
    "soluble", "hydrophilic", "hydrophobic", "aromatic", "polar", "acidic", "basic", "neutral",
    "positive", "negative", "strong", "weak", "tight", "broad", "sharp", "clean", "clear",
    "exact", "strict", "valid", "known", "novel", "unique", "common", "rare", "major", "minor",
    "primary", "secondary", "tertiary", "partial", "full", "complete", "intact", "broken",
    "divergent", "conserved", "variable", "hypervariable", "polymorphic", "synonymous",
    "monophyletic", "paraphyletic", "polyphyletic", "bifurcating", "concordant", "discordant",
    "monotonic", "symmetric", "asymmetric", "heterogeneous", "homogeneous", "informative",
    "parsimony", "bootstrap", "likelihood", "posterior", "probability", "confidence", "interval",
    "intervals", "calibration", "calibrated", "divergence", "radiation", "expansion", "contraction",
    "bottleneck", "refugia", "refugial", "deglacial", "interglacial", "glacial", "pastoral",
    "historic", "contemporary", "empirical", "simulated", "synthetic", "predicted", "observed",
    "inferred", "estimated", "measured", "computed", "derived", "extracted", "rescued",
    "retained", "removed", "filtered", "masked", "trimmed", "aligned", "phased", "rotated",
    "recoded", "partitioned", "unpartitioned", "concatenated", "coalescent", "quartet",
    "quartets", "attraction", "incomplete", "introgression", "hybridization", "admixture",
    "drift", "selection", "purifying", "balancing", "relaxation", "constraint", "turnover",
    "remodeling", "substitution", "substitutions", "mutation", "mutations", "deletion",
    "insertion", "inversion", "translocation", "rearrangement", "duplication", "conversion",
    "expression", "regulation", "immunity", "inflammation", "hemostasis", "coagulation",
    "complement", "vasoconstriction", "hematophagy", "digestion", "detoxification", "storage",
    "binding", "docking", "threading", "folding", "structure", "template", "crystal", "pocket",
    "cavity", "volume", "radius", "affinity", "anchor", "clamp", "donor", "acceptor", "frame",
    "scaffold", "barrel", "strand", "helix", "sheet", "coil", "bond", "bonds", "atom", "atoms",
    "residue", "residues", "motif", "motifs", "codon", "codons", "exon", "exons", "intron",
    "introns", "primer", "primers", "probe", "probes", "vector", "vectors", "pathogen",
    "pathogens", "disease", "diseases", "acaricide", "resistance", "target", "targets",
    "misc", "rna", "dna", "mrna", "rrna", "trna", "cdna", "cds", "orf", "orfs", "utr", "snp",
    "snps", "indel", "indels", "amber", "fossil", "fossils", "record", "records", "entry",
    "entries", "accession", "accessions", "assembly", "assemblies", "voucher", "vouchers",
    "biosample", "citation", "references", "source", "sources", "author", "authors", "journal",
    "volume", "issue", "page", "pages", "press", "doi", "url", "http", "https", "www", "html",
    "xml", "svg", "pdf", "png", "csv", "tsv", "json", "fasta", "newick", "nexus", "sqlite",
    "also", "even", "just", "still", "such", "many", "most", "more", "less", "much", "very",
    "some", "none", "both", "same", "other", "first", "second", "third", "fourth", "last",
    "next", "past", "best", "worst", "true", "false", "zero", "half", "fold", "times", "per",
    "via", "its", "his", "her", "our", "their", "them", "they", "who", "whom", "what", "how",
    "why", "out", "off", "non", "pre", "pro", "sub", "epi", "mis", "dis", "un", "re", "de",
    "intra", "inter", "multi", "semi", "pseudo", "homo", "hetero", "mono", "poly", "para",
    "auto", "allo", "endo", "ecto", "micro", "macro", "mega", "nano", "kilo", "bio", "eco",
    "evo", "geo", "phy", "tax", "mol", "gen", "seq", "aln", "var", "std", "min", "max", "avg",
    "abs", "rel", "raw", "net", "pos", "neg", "sig", "len", "deg", "col", "cols", "row", "rows",
    "num", "cnt", "val", "bin", "bit", "set", "map", "key", "tag", "tip", "tips", "sec", "err",
    "inf", "nan", "nil", "null", "end", "run", "runs", "box", "bar", "bars", "dot", "dots",
    "arc", "line", "lines", "cell", "cells", "tab", "tabs", "note", "notes", "text", "word",
    "words", "name", "names", "code", "codes", "flag", "flags", "tier", "tiers", "step", "steps",
    "pass", "fail", "skip", "warn", "info", "done", "open", "show", "hide", "view", "copy",
    "edit", "save", "load", "read", "draw", "plot", "sort", "rank", "gate", "gated", "test",
    "mark", "link", "links", "href", "src", "alt", "img", "div", "span", "pre", "sup", "sub",
    "cite", "ref", "refs", "fig", "figs", "tbl", "eq", "app", "suppl", "supp", "ver", "rev",
    "mod", "opt", "est", "obs", "exp", "cal", "sim", "par", "cov", "occ", "gap", "gaps", "het",
    "hom", "syn", "nsy", "anc", "dec", "inc", "del", "ins", "inv", "dup", "tra", "rec", "mut",
    "sel", "mig", "ext", "div", "rad", "age", "ages", "date", "dates", "time", "year", "years",
    "myr", "mya", "ka", "bp", "kb", "mb", "gb", "aa", "nt", "gc", "at", "pi", "hd", "fst", "dxy",
    "ld", "ne", "mu", "cu", "lpp", "ess", "bic", "aic", "lnl", "nrf", "rf", "rmsd", "tm",
    "beb", "lrt", "m0", "m1a", "m2a", "ry", "ry3", "jc", "k80", "hky", "gtr", "wag", "lg",
    "jtt", "paml", "mcmc", "msc", "ils", "lba", "rcfv", "msa", "qc", "qa", "id", "ids",
    "and", "ticks", "sort", "mitochondria", "saliva", "blood", "vector", "female", "male",
    "larva", "larval", "nymph", "adult", "adults", "egg", "eggs", "embryo", "embryos", "wild",
    "lab", "field", "rural", "urban", "coastal", "inland", "island", "islands", "basin",
    "valley", "plain", "plains", "ridge", "range", "ranges", "slope", "plateau", "steppe",
    "taiga", "tundra", "desert", "savanna", "meadow", "meadows", "woodland", "woodlands",
    "ecotone", "ecotones", "habitat", "habitats", "biome", "biomes", "zone", "zones", "area",
    "site", "spot", "belt", "ring", "band", "peak", "peaks", "rise", "fall", "drop", "jump",
    "split", "splits", "merge", "node", "edge", "edges", "path", "paths", "hub", "hubs", "hull",
    "hulls", "star", "mesh", "grid", "list", "pair", "pairs", "set", "sets", "part", "parts",
    "unit", "units", "size", "sizes", "mass", "area", "depth", "width", "scale", "span",
    "phase", "stage", "state", "level", "trend", "mode", "modes", "rate", "flow", "flux",
    "pool", "pools", "bank", "load", "peak", "wave", "pulse", "cycle", "drift", "sweep",
    "event", "case", "cases", "fact", "rule", "rules", "law", "laws", "plan", "goal", "task",
    "work", "play", "move", "turn", "push", "pull", "hold", "keep", "take", "give", "make",
    "find", "seek", "call", "read", "send", "stop", "exit", "kill", "wait", "back", "down",
    "left", "right", "high", "near", "far", "slow", "fast", "wide", "deep", "flat", "thin",
    "thick", "hard", "soft", "warm", "cold", "cool", "hot", "dry", "wet", "raw", "pure",
    "fine", "good", "poor", "rich", "dead", "live", "free", "full", "half", "true", "able",
    "sure", "safe", "main", "core", "dual", "self", "vice", "anti", "meta", "mini", "maxi",
    "zero", "both", "same", "each", "some", "many", "most", "much", "less", "more", "very",
    "ever", "even", "also", "then", "than", "when", "what", "whom", "that", "this", "from",
    "into", "onto", "upon", "over", "with", "down", "back", "away", "here", "well", "once",
    "only", "just", "such", "like", "else", "thus", "hence", "there", "where", "while", "since",
    "until", "after", "prior", "about", "above", "below", "under", "along", "among", "around",
    "beyond", "toward", "towards", "across", "during", "within", "without", "through", "between",
    "against", "because", "despite", "although", "though", "unless", "whether", "however",
    "therefore", "moreover", "further", "finally", "notably", "overall", "broadly", "closely",
    "tightly", "cleanly", "sharply", "weakly", "strongly", "directly", "indirectly", "mostly",
    "largely", "mainly", "partly", "nearly", "almost", "roughly", "about", "highly", "fully",
    "rapidly", "slowly", "deeply", "widely", "easily", "simply", "merely", "solely", "purely",
    "really", "actually", "likely", "unlikely", "indeed", "instead", "rather", "either",
    "neither", "whether", "perhaps", "maybe", "always", "never", "often", "seldom", "rarely",
    "usually", "typically", "generally", "normally", "currently", "recently", "formerly",
    "previously", "initially", "originally", "ultimately", "eventually", "simultaneously",
    "consequently", "accordingly", "specifically", "especially", "particularly", "exclusively",
    "independently", "monophyletically", "paraphyletically", "symmetrically", "asymmetrically",
    "chronologically", "morphologically", "physiologically", "ecologically", "evolutionarily",
    "phylogenetically", "structurally", "functionally", "statistically", "empirically",
    "genomically", "molecularly", "temporally", "spatially", "globally", "locally", "regionally",
];

/// Lexicon of study-specific binomials and genera paired with universal ICZN/ICN rules.
#[derive(Debug, Clone, Default)]
pub struct TaxonItalicLexicon {
    pub genera: BTreeSet<String>,
    pub known_epithets: BTreeSet<String>,
    pub genus_initials: BTreeMap<char, BTreeSet<String>>,
    pub excluded_higher_ranks: BTreeSet<String>,
}

impl TaxonItalicLexicon {
    /// Creates an empty lexicon pre-seeded with standard higher-rank exclusions.
    pub fn new() -> Self {
        let mut excluded_higher_ranks = BTreeSet::new();
        for &w in DEFAULT_EXCLUDED_HIGHER_RANKS {
            excluded_higher_ranks.insert(w.to_string());
        }
        Self {
            genera: BTreeSet::new(),
            known_epithets: BTreeSet::new(),
            genus_initials: BTreeMap::new(),
            excluded_higher_ranks,
        }
    }

    /// Registers a family, subfamily, order, or clade label that must remain roman.
    pub fn exclude_higher_rank(&mut self, label: &str) {
        for raw_tok in label.split(|c: char| !c.is_ascii_alphabetic()) {
            if raw_tok.len() >= 3 && raw_tok.as_bytes()[0].is_ascii_uppercase() {
                if !self.genera.contains(raw_tok) {
                    self.excluded_higher_ranks.insert(raw_tok.to_string());
                }
            }
        }
    }

    /// Extracts genus and species epithet(s) from a taxon string such as `"Rhipicephalus appendiculatus"`,
    /// `"B_T012 | Ixodes ricinus"`, or `"Ixodidae (Ixodes scapularis)"`.
    pub fn ingest_species_str(&mut self, raw: &str) {
        let s = raw.trim();
        if s.is_empty() {
            return;
        }
        // Scan adjacent alphabetic tokens to handle leading slot prefixes, parens, or clade labels
        let tokens = split_alpha_tokens(s);
        let mut i = 0;
        while i < tokens.len() {
            let (s0, e0) = tokens[i];
            let g = &s[s0..e0];
            let is_title_genus = is_valid_genus_shape(g)
                && !is_higher_rank_suffix(g)
                && !self.excluded_higher_ranks.contains(g);
            if is_title_genus && i + 1 < tokens.len() {
                let (s1, e1) = tokens[i + 1];
                let gap = &s[e0..s1];
                let ep = &s[s1..e1];
                if gap.chars().all(|c| c == ' ') && is_valid_epithet(ep) {
                    self.register_genus(g);
                    self.known_epithets.insert(ep.to_string());
                    // Optional trinomial / subspecies epithet
                    if i + 2 < tokens.len() {
                        let (s2, e2) = tokens[i + 2];
                        let gap2 = &s[e1..s2];
                        let ep2 = &s[s2..e2];
                        if gap2.chars().all(|c| c == ' ') && is_valid_epithet(ep2) {
                            self.known_epithets.insert(ep2.to_string());
                            i += 3;
                            continue;
                        }
                    }
                    i += 2;
                    continue;
                }
                // Check `<Genus> spp.` / `<Genus> sp.`
                if gap.chars().all(|c| c == ' ') && (ep == "spp" || ep == "sp") {
                    self.register_genus(g);
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }
    }

    /// Registers a known standalone genus if it passes shape and higher-rank checks.
    pub fn register_genus(&mut self, genus: &str) {
        if !is_valid_genus_shape(genus)
            || is_higher_rank_suffix(genus)
            || self.excluded_higher_ranks.contains(genus)
        {
            return;
        }
        self.genera.insert(genus.to_string());
        if let Some(ch) = genus.chars().next() {
            self.genus_initials
                .entry(ch)
                .or_default()
                .insert(genus.to_string());
        }
    }

    /// Builds a lexicon from raw species names and excluded higher-rank labels.
    pub fn from_species_and_families<S1: AsRef<str>, S2: AsRef<str>>(
        species: impl IntoIterator<Item = S1>,
        families: impl IntoIterator<Item = S2>,
    ) -> Self {
        let mut lex = Self::new();
        for f in families {
            let f_trim = f.as_ref().trim();
            if !f_trim.is_empty() && !f_trim.contains(' ') {
                lex.exclude_higher_rank(f_trim);
            }
        }
        for sp in species {
            lex.ingest_species_str(sp.as_ref());
        }
        lex
    }

    /// Builds a lexicon from a full declarative study config, report, and manifest.
    pub fn from_study(
        cfg: &DeclarativeStudyConfig,
        report: &MultiCompartmentStudyReport,
        manifest: &SupervisorRunManifest,
    ) -> Self {
        let mut lex = Self::new();
        for sl in &cfg.species_slots {
            let fam = sl.family.trim();
            if !fam.is_empty() {
                lex.exclude_higher_rank(fam);
            }
        }
        for seq in &manifest.sequences {
            let cg = seq.clade_group.trim();
            if !cg.is_empty() {
                lex.exclude_higher_rank(cg);
            }
        }
        for sl in &cfg.species_slots {
            lex.ingest_species_str(&sl.species);
        }
        if let Some(ref rps) = cfg.reference_protein_species {
            lex.ingest_species_str(rps);
        }
        lex.ingest_species_str(&cfg.anchor_species);
        for sc in &cfg.skyline_cohorts {
            lex.ingest_species_str(&sc.clade_lineage);
            for inner in extract_parentheticals(&sc.region_label) {
                lex.ingest_species_str(inner);
            }
        }
        for seq in &manifest.sequences {
            lex.ingest_species_str(&seq.organism);
        }
        for fam in &report.functional_families {
            for rec in &fam.records_meta {
                lex.ingest_species_str(&rec.organism);
            }
        }
        for pop in &report.popset_skylines {
            lex.ingest_species_str(&pop.species);
        }
        for ab in &report.abba_baba_tests {
            lex.ingest_species_str(&ab.p1_taxon);
            lex.ingest_species_str(&ab.p2_taxon);
            lex.ingest_species_str(&ab.p3_donor_taxon);
        }
        for card in &cfg.figure_theme.fig1_clade_cards {
            lex.ingest_species_str(&card.4);
        }
        lex
    }

    /// Builds a lexicon from `manifest` and `study` (used by figure renderers).
    pub fn from_manifest_and_study(
        manifest: &SupervisorRunManifest,
        study: &MultiCompartmentStudyReport,
    ) -> Self {
        let mut lex = Self::new();
        for seq in &manifest.sequences {
            if !seq.clade_group.trim().is_empty() {
                lex.exclude_higher_rank(&seq.clade_group);
            }
        }
        for seq in &manifest.sequences {
            lex.ingest_species_str(&seq.organism);
        }
        for fam in &study.functional_families {
            for rec in &fam.records_meta {
                lex.ingest_species_str(&rec.organism);
            }
        }
        for pop in &study.popset_skylines {
            lex.ingest_species_str(&pop.species);
        }
        for ab in &study.abba_baba_tests {
            lex.ingest_species_str(&ab.p1_taxon);
            lex.ingest_species_str(&ab.p2_taxon);
            lex.ingest_species_str(&ab.p3_donor_taxon);
        }
        lex
    }

    /// Builds a lexicon from a slice of skyline cohorts (used by Figure 4A / 4B).
    pub fn from_skyline_cohorts(cohorts: &[DetailedPopsetSkyline]) -> Self {
        let mut lex = Self::new();
        for c in cohorts {
            lex.ingest_species_str(&c.species);
            lex.ingest_species_str(&c.clade_lineage);
            for inner in extract_parentheticals(&c.region_label) {
                lex.ingest_species_str(inner);
            }
        }
        lex
    }

    /// Returns non-overlapping byte-offset `(start, end)` spans to italicize in plain text.
    pub fn find_italic_spans(&self, plain: &str) -> Vec<(usize, usize)> {
        let bytes = plain.as_bytes();
        let tokens = split_alpha_tokens(plain);
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;

        while i < tokens.len() {
            let (s0, e0) = tokens[i];
            let tok = &plain[s0..e0];

            // Skip tokens inside URLs, DOIs, or attached to digits/underscores (accessions, IDs)
            if is_inside_url_or_doi(plain, s0) || is_identifier_attached(bytes, s0, e0) {
                i += 1;
                continue;
            }

            // Rule 1: Abbreviated binomial `X. epithet`
            if tok.len() == 1 && bytes[s0].is_ascii_uppercase() && e0 < bytes.len() && bytes[e0] == b'.' {
                let ch = tok.chars().next().unwrap();
                if self.genus_initials.contains_key(&ch) && i + 1 < tokens.len() {
                    let (s1, e1) = tokens[i + 1];
                    let ep = &plain[s1..e1];
                    if s1 == e0 + 2
                        && bytes[e0 + 1] == b' '
                        && self.known_epithets.contains(ep)
                        && !is_identifier_attached(bytes, s1, e1)
                    {
                        let mut end = e1;
                        let mut next_i = i + 2;
                        if next_i < tokens.len() {
                            let (s2, e2) = tokens[next_i];
                            let ep2 = &plain[s2..e2];
                            if s2 == e1 + 1
                                && bytes[e1] == b' '
                                && self.known_epithets.contains(ep2)
                                && !is_identifier_attached(bytes, s2, e2)
                            {
                                end = e2;
                                next_i += 1;
                            }
                        }
                        spans.push((s0, end));
                        i = next_i;
                        continue;
                    }
                }
            }

            // Rule 2: Known genus (binomial, trinomial, `<Genus> spp.`/`sp.`, or standalone)
            if self.genera.contains(tok) {
                // Check `<Genus> <epithet> [<epithet2>]`
                if i + 1 < tokens.len() {
                    let (s1, e1) = tokens[i + 1];
                    let w1 = &plain[s1..e1];
                    let single_space = s1 == e0 + 1 && bytes[e0] == b' ';
                    if single_space
                        && self.known_epithets.contains(w1)
                        && !is_identifier_attached(bytes, s1, e1)
                    {
                        let mut end = e1;
                        let mut next_i = i + 2;
                        if next_i < tokens.len() {
                            let (s2, e2) = tokens[next_i];
                            let w2 = &plain[s2..e2];
                            if s2 == e1 + 1
                                && bytes[e1] == b' '
                                && self.known_epithets.contains(w2)
                                && !is_identifier_attached(bytes, s2, e2)
                            {
                                end = e2;
                                next_i += 1;
                            }
                        }
                        spans.push((s0, end));
                        i = next_i;
                        continue;
                    }
                    // `<Genus> spp.` / `sp.` / `cf.` / `aff.` -> italicize genus only
                    if single_space && is_roman_taxon_abbrev(w1, bytes, e1) {
                        spans.push((s0, e0));
                        i += 2;
                        continue;
                    }
                }
                // Standalone genus (keep `>= 4` chars, or `len == 3` when preceded by "Genus ")
                if tok.len() >= 4 || is_preceded_by_genus_keyword(plain, s0) {
                    spans.push((s0, e0));
                    i += 1;
                    continue;
                }
            }

            // Rule 3: Universal `<UnknownGenus> spp.` / `sp.` (e.g. `GenusA spp.`, `Wolbachia sp.`)
            if is_universal_genus_candidate(tok, &self.excluded_higher_ranks) && i + 1 < tokens.len() {
                let (s1, e1) = tokens[i + 1];
                let w1 = &plain[s1..e1];
                if s1 == e0 + 1 && bytes[e0] == b' ' && (w1 == "spp" || w1 == "sp") {
                    let dot_ok = e1 < bytes.len() && bytes[e1] == b'.';
                    if dot_ok {
                        spans.push((s0, e0));
                        i += 2;
                        continue;
                    }
                }
            }

            // Rule 4: Universal `Genus <Name>` / `genus <Name>`
            if is_preceded_by_genus_keyword(plain, s0)
                && is_valid_genus_shape(tok)
                && tok.len() >= 4
                && !is_higher_rank_suffix(tok)
                && !self.excluded_higher_ranks.contains(tok)
            {
                spans.push((s0, e0));
                i += 1;
                continue;
            }

            i += 1;
        }

        spans
    }

    /// Italicizes matching spans in HTML prose/tables while preserving tags, entities, and
    /// skipping the interior of `<em>`, `<i>`, `<code>`, `<pre>`, `<script>`, `<style>`, `<svg>`, `<a>`.
    pub fn italicize_html(&self, html: &str) -> String {
        let mut out = String::with_capacity(html.len() + 256);
        let bytes = html.as_bytes();
        let mut cur = 0usize;
        let mut skip_em = 0usize;
        let mut skip_i = 0usize;
        let mut skip_code = 0usize;
        let mut skip_pre = 0usize;
        let mut skip_script = 0usize;
        let mut skip_style = 0usize;
        let mut skip_svg = 0usize;
        let mut skip_a = 0usize;

        while cur < bytes.len() {
            if bytes[cur] == b'<' {
                let Some(rel_end) = html[cur..].find('>') else {
                    out.push_str(&html[cur..]);
                    break;
                };
                let tag_end = cur + rel_end + 1;
                let tag = &html[cur..tag_end];
                out.push_str(tag);
                if let Some((is_close, is_self, name)) = parse_html_tag_name(tag) {
                    if !is_self {
                        let slot = match name.as_str() {
                            "em" => Some(&mut skip_em),
                            "i" => Some(&mut skip_i),
                            "code" => Some(&mut skip_code),
                            "pre" => Some(&mut skip_pre),
                            "script" => Some(&mut skip_script),
                            "style" => Some(&mut skip_style),
                            "svg" => Some(&mut skip_svg),
                            "a" => Some(&mut skip_a),
                            _ => None,
                        };
                        if let Some(depth) = slot {
                            if is_close {
                                *depth = depth.saturating_sub(1);
                            } else {
                                *depth += 1;
                            }
                        }
                    }
                }
                cur = tag_end;
                continue;
            }

            let next_lt = html[cur..].find('<').map(|d| cur + d).unwrap_or(bytes.len());
            let text_chunk = &html[cur..next_lt];
            let in_skip = (skip_em | skip_i | skip_code | skip_pre | skip_script | skip_style | skip_svg | skip_a) > 0;
            if in_skip || !text_chunk.as_bytes().iter().any(|b| b.is_ascii_uppercase()) {
                out.push_str(text_chunk);
            } else {
                // Split around HTML entities so `&amp;` / `&lt;` never confuse token boundaries
                let spans = self.find_italic_spans_ignoring_entities(text_chunk);
                emit_wrapped(text_chunk, &spans, "<em>", "</em>", false, &mut out);
            }
            cur = next_lt;
        }
        out
    }

    /// Italicizes matching spans in already-escaped LaTeX prose while skipping math (`$...$`),
    /// `\textit{...}`, `\emph{...}`, `\texttt{...}`, `\url{...}`, `\cite{...}`, `\includegraphics`,
    /// `\begin{...}`, `\end{...}`, `\label{...}`, `\ref{...}`, and control sequences.
    pub fn italicize_tex(&self, tex: &str) -> String {
        let mut out = String::with_capacity(tex.len() + 128);
        let bytes = tex.as_bytes();
        let mut cur = 0usize;
        let mut in_math = false;

        while cur < bytes.len() {
            let b = bytes[cur];
            if b == b'\\' {
                if cur + 1 < bytes.len() && bytes[cur + 1] == b'$' {
                    out.push_str("\\$");
                    cur += 2;
                    continue;
                }
                if cur + 1 < bytes.len() && !bytes[cur + 1].is_ascii_alphabetic() {
                    let ch = tex[cur + 1..].chars().next().unwrap();
                    out.push('\\');
                    out.push(ch);
                    cur += 1 + ch.len_utf8();
                    continue;
                }
                let mut cmd_end = cur + 1;
                while cmd_end < bytes.len() && bytes[cmd_end].is_ascii_alphabetic() {
                    cmd_end += 1;
                }
                let cmd = &tex[cur + 1..cmd_end];
                let skip_brace = matches!(
                    cmd,
                    "textit" | "emph" | "texttt" | "url" | "href" | "cite" | "label" | "ref"
                        | "begin" | "end" | "includegraphics" | "bibitem" | "input"
                );
                out.push_str(&tex[cur..cmd_end]);
                cur = cmd_end;
                if skip_brace {
                    // Skip optional [...]
                    if cur < bytes.len() && bytes[cur] == b'[' {
                        if let Some(close) = find_matching_delim(tex, cur, b'[', b']') {
                            out.push_str(&tex[cur..close]);
                            cur = close;
                        }
                    }
                    // Skip balanced {...}
                    if cur < bytes.len() && bytes[cur] == b'{' {
                        if let Some(close) = find_matching_delim(tex, cur, b'{', b'}') {
                            out.push_str(&tex[cur..close]);
                            cur = close;
                        }
                    }
                    // Second arg for \href{url}{text}
                    if cmd == "href" && cur < bytes.len() && bytes[cur] == b'{' {
                        if let Some(close) = find_matching_delim(tex, cur, b'{', b'}') {
                            out.push_str(&tex[cur..close]);
                            cur = close;
                        }
                    }
                }
                continue;
            }
            if b == b'$' {
                in_math = !in_math;
                out.push('$');
                cur += 1;
                continue;
            }
            if b == b'{' || b == b'}' {
                out.push(b as char);
                cur += 1;
                continue;
            }

            let mut end = cur;
            while end < bytes.len() && bytes[end] != b'\\' && bytes[end] != b'$' && bytes[end] != b'{' && bytes[end] != b'}' {
                end += 1;
            }
            let chunk = &tex[cur..end];
            if in_math || !chunk.as_bytes().iter().any(|c| c.is_ascii_uppercase()) {
                out.push_str(chunk);
            } else {
                let spans = self.find_italic_spans(chunk);
                emit_wrapped(chunk, &spans, "\\textit{", "}", false, &mut out);
            }
            cur = end;
        }
        out
    }

    /// Formats plain unescaped text for SVG `<text>` elements, escaping XML entities and
    /// wrapping taxonomic binomials/genera in `<tspan font-style="italic">...</tspan>`.
    pub fn italicize_svg_xml(&self, plain: &str) -> String {
        let spans = self.find_italic_spans(plain);
        if spans.is_empty() {
            return xml_esc_local(plain);
        }
        let mut out = String::with_capacity(plain.len() + spans.len() * 40);
        emit_wrapped(
            plain,
            &spans,
            "<tspan font-style=\"italic\">",
            "</tspan>",
            true,
            &mut out,
        );
        out
    }

    fn find_italic_spans_ignoring_entities(&self, chunk: &str) -> Vec<(usize, usize)> {
        let raw = self.find_italic_spans(chunk);
        if raw.is_empty() || !chunk.contains('&') {
            return raw;
        }
        let entity_ranges = find_entity_ranges(chunk);
        raw.into_iter()
            .filter(|&(s, e)| {
                !entity_ranges
                    .iter()
                    .any(|&(es, ee)| s < ee && e > es)
            })
            .collect()
    }
}

fn emit_wrapped(
    src: &str,
    spans: &[(usize, usize)],
    open: &str,
    close: &str,
    xml_escape_text: bool,
    out: &mut String,
) {
    let mut pos = 0usize;
    for &(s, e) in spans {
        if s > pos {
            let plain = &src[pos..s];
            if xml_escape_text {
                out.push_str(&xml_esc_local(plain));
            } else {
                out.push_str(plain);
            }
        }
        out.push_str(open);
        let hit = &src[s..e];
        if xml_escape_text {
            out.push_str(&xml_esc_local(hit));
        } else {
            out.push_str(hit);
        }
        out.push_str(close);
        pos = e;
    }
    if pos < src.len() {
        let tail = &src[pos..];
        if xml_escape_text {
            out.push_str(&xml_esc_local(tail));
        } else {
            out.push_str(tail);
        }
    }
}

fn xml_esc_local(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn split_alpha_tokens(s: &str) -> Vec<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            tokens.push((start, i));
        } else {
            i += 1;
        }
    }
    tokens
}

fn find_entity_ranges(s: &str) -> Vec<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let mut j = i + 1;
            while j < bytes.len() && j - i <= 10 && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'#') {
                j += 1;
            }
            if j < bytes.len() && j > i + 1 && bytes[j] == b';' {
                out.push((i, j + 1));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn is_valid_genus_shape(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() >= 3 && b[0].is_ascii_uppercase() && b[1..].iter().all(|c| c.is_ascii_lowercase())
}

fn is_universal_genus_candidate(tok: &str, excluded: &BTreeSet<String>) -> bool {
    let b = tok.as_bytes();
    if b.len() < 3 || !b[0].is_ascii_uppercase() {
        return false;
    }
    if b[1..].iter().all(|c| c.is_ascii_uppercase()) {
        return false; // reject all-caps acronyms (DNA, PCR, ATP)
    }
    if !b[1..].iter().any(|c| c.is_ascii_lowercase()) {
        return false;
    }
    if is_higher_rank_suffix(tok) || excluded.contains(tok) {
        return false;
    }
    true
}

fn is_higher_rank_suffix(tok: &str) -> bool {
    let lc = tok.to_ascii_lowercase();
    HIGHER_RANK_SUFFIXES
        .iter()
        .any(|suf| lc.len() > suf.len() + 1 && lc.ends_with(suf))
}

fn is_valid_epithet(tok: &str) -> bool {
    tok.len() >= 3
        && tok.bytes().all(|b| b.is_ascii_lowercase())
        && !EXCLUDED_EPITHETS.contains(&tok)
}

fn is_roman_taxon_abbrev(w: &str, bytes: &[u8], w_end: usize) -> bool {
    matches!(w, "spp" | "sp" | "cf" | "aff") && w_end < bytes.len() && bytes[w_end] == b'.'
}

fn is_preceded_by_genus_keyword(s: &str, start: usize) -> bool {
    let prefix = &s[..start];
    if let Some(trimmed) = prefix.strip_suffix(' ') {
        return trimmed.ends_with("Genus")
            || trimmed.ends_with("genus")
            || trimmed.ends_with("genera");
    }
    false
}

fn is_identifier_attached(bytes: &[u8], s: usize, e: usize) -> bool {
    if s > 0 && (bytes[s - 1] == b'_' || bytes[s - 1].is_ascii_digit()) {
        return true;
    }
    if e < bytes.len() && (bytes[e] == b'_' || bytes[e].is_ascii_digit()) {
        return true;
    }
    false
}

fn is_inside_url_or_doi(s: &str, start: usize) -> bool {
    let ws = s[..start]
        .rfind(|c: char| c.is_whitespace() || c == '(' || c == '<' || c == '"' || c == '\'')
        .map(|i| i + 1)
        .unwrap_or(0);
    let prefix = &s[ws..start];
    prefix.contains("http://")
        || prefix.contains("https://")
        || prefix.contains("doi.org/")
        || prefix.starts_with("www.")
        || prefix.starts_with("10.")
}

fn extract_parentheticals(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(open) = rest.find('(') {
        let after = &rest[open + 1..];
        if let Some(close) = after.find(')') {
            out.push(&after[..close]);
            rest = &after[close + 1..];
        } else {
            break;
        }
    }
    out
}

fn parse_html_tag_name(tag: &str) -> Option<(bool, bool, String)> {
    let inner = tag.strip_prefix('<')?.strip_suffix('>')?.trim();
    if inner.is_empty() || inner.starts_with('!') || inner.starts_with('?') {
        return None;
    }
    let is_close = inner.starts_with('/');
    let is_self = inner.ends_with('/');
    let body = inner.trim_start_matches('/').trim_end_matches('/').trim();
    let name: String = body
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase();
    if name.is_empty() {
        None
    } else {
        Some((is_close, is_self, name))
    }
}

fn find_matching_delim(s: &str, open_idx: usize, open_ch: u8, close_ch: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if b == open_ch {
            depth += 1;
        } else if b == close_ch {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i + 1);
            }
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_lex() -> TaxonItalicLexicon {
        TaxonItalicLexicon::from_species_and_families(
            [
                "Rhipicephalus appendiculatus",
                "Rhipicephalus sanguineus",
                "Nuttalliella namaqua",
                "Ixodes scapularis",
                "Ixodes ricinus",
                "Argas persicus",
                "Dermacentor reticulatus",
                "Amblyomma americanum",
                "Haemaphysalis longicornis",
            ],
            [
                "Ixodidae",
                "Argasidae",
                "Nuttalliellidae",
                "Rhipicephalinae",
                "Amblyomminae",
                "Haemaphysalinae",
                "Dermacentorinae",
            ],
        )
    }

    #[test]
    fn test_binomials_abbreviations_and_author_initials() {
        let lex = sample_lex();
        let html = lex.italicize_html(
            "Compare Rhipicephalus appendiculatus and R. sanguineus with Nuttalliella namaqua; cited by B. P. White and G. C. Paesen.",
        );
        assert_eq!(
            html,
            "Compare <em>Rhipicephalus appendiculatus</em> and <em>R. sanguineus</em> with <em>Nuttalliella namaqua</em>; cited by B. P. White and G. C. Paesen."
        );
    }

    #[test]
    fn test_standalone_genera_spp_and_hyphens() {
        let lex = sample_lex();
        let html = lex.italicize_html(
            "GenusA spp. and Ixodes spp. plus Wolbachia sp. contrast with Argas-Ixodes, intra-Ixodes, and Ixodes frequently confounding trees.",
        );
        assert_eq!(
            html,
            "<em>GenusA</em> spp. and <em>Ixodes</em> spp. plus <em>Wolbachia</em> sp. contrast with <em>Argas</em>-<em>Ixodes</em>, intra-<em>Ixodes</em>, and <em>Ixodes</em> frequently confounding trees."
        );
    }

    #[test]
    fn test_higher_ranks_and_protected_tags_untouched() {
        let lex = sample_lex();
        let html = lex.italicize_html(
            "Order Ixodida (Ixodidae, Argasidae, Metastriata, Prostriata): <em>Ixodes ricinus</em> <code>Ixodes</code> <pre>Ixodes scapularis</pre> <a href=\"https://example.org/Ixodes\">https://example.org/Ixodes</a>",
        );
        assert_eq!(
            html,
            "Order Ixodida (Ixodidae, Argasidae, Metastriata, Prostriata): <em>Ixodes ricinus</em> <code>Ixodes</code> <pre>Ixodes scapularis</pre> <a href=\"https://example.org/Ixodes\">https://example.org/Ixodes</a>"
        );
    }

    #[test]
    fn test_latex_and_svg_xml_escaping() {
        let lex = sample_lex();
        let tex = lex.italicize_tex(
            "Prostriata (Ixodes) & \\textit{Argas persicus} vs. R. sanguineus \\cite{ref1} $\\alpha$",
        );
        assert_eq!(
            tex,
            "Prostriata (\\textit{Ixodes}) & \\textit{Argas persicus} vs. \\textit{R. sanguineus} \\cite{ref1} $\\alpha$"
        );
        let svg = lex.italicize_svg_xml("Rhipicephalus & Ixodes spp.");
        assert_eq!(
            svg,
            "<tspan font-style=\"italic\">Rhipicephalus</tspan> &amp; <tspan font-style=\"italic\">Ixodes</tspan> spp."
        );
    }

    #[test]
    fn test_genus_keyword_and_accessions() {
        let lex = sample_lex();
        let html = lex.italicize_html("Genus Cornupalpatum vs. XR_Ixodes_1 and B_T012");
        assert_eq!(
            html,
            "Genus <em>Cornupalpatum</em> vs. XR_Ixodes_1 and B_T012"
        );
    }
}
