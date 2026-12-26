//! Declarative 3D PDB structural profiles, PCA ligand projection, multi-metal active-site
//! rendering (Figure 5 Panel D), and Supplemental Figure S1 motif/annotation profile resolution.
//!
//! Private sibling submodule of `supervisor_figures` extracted to keep `supervisor_figures.rs`
//! well below the 384 KB GitHub Blackbird Code Search ceiling while unifying Figure 5 Panel D
//! and Supplemental Figure S1 template metadata under a single table-driven source of truth.

use super::{build_orthonormal_frame_3d, finite_or, truncate_word_clean, xml_esc, FigureStudyTheme};
use crate::supervisor::{PdbHetAtom, SupervisedPdbStructure};
use serde::{Deserialize, Serialize};

/// JSON-serializable 3D PDB Panel D annotation profile embeddable in any declarative study JSON
/// (`figure_theme.pdb_panel_profile`) so new crystal/cryo-EM structures require zero Rust edits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonPdbPanelProfile {
    #[serde(default)]
    pub code_token: String,
    pub upper_corners: [String; 4],
    pub lower_header: String,
    pub pocket_banner: String,
    #[serde(default = "default_anc_lbl")]
    pub metal_anchor_atom_lbl: String,
    #[serde(default = "default_anc_lbl")]
    pub non_metal_anchor_atom_lbl: String,
    #[serde(default = "default_anc_colors")]
    pub non_metal_anchor_colors: (String, String),
    pub bond_prefix: String,
    pub bond_suffix: String,
    pub footer_bond_prefix: String,
    pub lower_legend: String,
    #[serde(default)]
    pub default_tpl_name: String,
    #[serde(default = "default_het_unit")]
    pub het_unit: String,
}

fn default_anc_lbl() -> String {
    "Anc".to_string()
}
fn default_anc_colors() -> (String, String) {
    ("#d97706".to_string(), "#78350f".to_string())
}
fn default_het_unit() -> String {
    "HET".to_string()
}

/// JSON-serializable Supplemental Figure S1 motif & annotation profile embeddable in any
/// declarative study JSON (`figure_theme.supp_s1_profile`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonSuppS1Profile {
    #[serde(default)]
    pub motifs: Vec<String>,
    #[serde(default = "default_true_flag")]
    pub strip_heme_motifs: bool,
    #[serde(default = "default_true_flag")]
    pub strip_gxgxxg_motifs: bool,
    #[serde(default)]
    pub strip_his_motifs: bool,
    pub feature_id: String,
    pub feature_label: String,
    pub feature_description: String,
    pub status_window_suffix: String,
}

fn default_true_flag() -> bool {
    true
}

impl From<&PdbPanelProfile> for JsonPdbPanelProfile {
    fn from(p: &PdbPanelProfile) -> Self {
        Self {
            code_token: p.code_token.to_string(),
            upper_corners: [
                p.upper_corners[0].to_string(),
                p.upper_corners[1].to_string(),
                p.upper_corners[2].to_string(),
                p.upper_corners[3].to_string(),
            ],
            lower_header: p.lower_header.to_string(),
            pocket_banner: p.pocket_banner.to_string(),
            metal_anchor_atom_lbl: p.metal_anchor_atom_lbl.to_string(),
            non_metal_anchor_atom_lbl: p.non_metal_anchor_atom_lbl.to_string(),
            non_metal_anchor_colors: (
                p.non_metal_anchor_colors.0.to_string(),
                p.non_metal_anchor_colors.1.to_string(),
            ),
            bond_prefix: p.bond_prefix.to_string(),
            bond_suffix: p.bond_suffix.to_string(),
            footer_bond_prefix: p.footer_bond_prefix.to_string(),
            lower_legend: p.lower_legend.to_string(),
            default_tpl_name: p.default_tpl_name.to_string(),
            het_unit: p.het_unit.to_string(),
        }
    }
}

/// Declarative annotation profile for a curated non-heme PDB structural template in Figure 5 Panel D.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PdbPanelProfile {
    pub(crate) code_token: &'static str,
    pub(crate) upper_corners: [&'static str; 4], // [top_left, top_right, bottom_left, bottom_right]
    pub(crate) lower_header: &'static str,
    pub(crate) pocket_banner: &'static str,
    pub(crate) metal_anchor_atom_lbl: &'static str,
    pub(crate) non_metal_anchor_atom_lbl: &'static str,
    pub(crate) non_metal_anchor_colors: (&'static str, &'static str),
    pub(crate) bond_prefix: &'static str,
    pub(crate) bond_suffix: &'static str,
    pub(crate) footer_bond_prefix: &'static str,
    pub(crate) lower_legend: &'static str,
    pub(crate) default_tpl_name: &'static str,
    pub(crate) het_unit: &'static str,
}

const PDB_PANEL_PROFILES: &[PdbPanelProfile] = &[
    PdbPanelProfile {
        code_token: "1LI1",
        upper_corners: [
            "● C4-1 Disulfide Core (Cys20–111)",
            "● Trimeric NC1 Hexamer Cap",
            "● HSQTT Recognition Loop",
            "● Met93–Hyl211 Sulfilimine Site",
        ],
        lower_header: "Lower: NC1 Sulfilimine Interface Pocket (ACT A 2009) & Hyl211–Nζ Anchor",
        pocket_banner: "Met93–Hyl211 Sulfilimine Pocket & C4 Disulfide Core",
        metal_anchor_atom_lbl: "Anc",
        non_metal_anchor_atom_lbl: "Nζ",
        non_metal_anchor_colors: ("#2563eb", "#1e3a8a"),
        bond_prefix: "Hyl211",
        bond_suffix: "Nζ–ACT",
        footer_bond_prefix: "Hyl211 Nζ–ACT",
        lower_legend: "● Hyl211 Nζ  ● Interface O⁻  ● Pocket C  ● Sulfilimine Crosslink Pocket",
        default_tpl_name: "1LI1_A",
        het_unit: "HET",
    },
    PdbPanelProfile {
        code_token: "4J05",
        upper_corners: [
            "● TM1–TM6 N-Domain Bundle (31–228)",
            "● TM7–TM12 C-Domain Bundle (298–518)",
            "● MFS H⁺–Pᵢ Symport Core (Gln177 / Asp324)",
            "● TM11 Anchor (Asn431–PO₄)",
        ],
        lower_header: "Lower: Occluded PO₄ Substrate (A 600, 5 Atoms) & Asn431–Nδ2 Polar Anchor",
        pocket_banner: "MFS H⁺–Pᵢ Symport Core (Gln177 / Tyr150 / Asp324 / Asn431)",
        metal_anchor_atom_lbl: "Anc",
        non_metal_anchor_atom_lbl: "Nδ",
        non_metal_anchor_colors: ("#2563eb", "#1e3a8a"),
        bond_prefix: "Asn431",
        bond_suffix: "Nδ2–PO₄",
        footer_bond_prefix: "Asn431 Nδ2–PO₄",
        lower_legend: "● PO₄ Phosphorus (P)  ● Orthophosphate O⁻  ● Asn431 Nδ2  ● H⁺–Pᵢ Pocket",
        default_tpl_name: "4J05_A",
        het_unit: "PO₄",
    },
    PdbPanelProfile {
        code_token: "1LZI",
        upper_corners: [
            "● GT-A Rossmann Fold (UDP-GalNAc Donor)",
            "● DXD Mn²⁺ Motif (Asp211–Val212–Asp213)",
            "● H-Antigen Acceptor Cleft (Fucα1-2Gal)",
            "● A/B Specificity Switch (Leu266 / Gly268)",
        ],
        lower_header: "Lower: Active-Site UDP (A 475) + Mn²⁺ (A 406) & Asp213–Oδ2 DXD Coordination",
        pocket_banner: "DXD Motif (Asp211–Asp213) & Leu266 / Gly268 A/B Specificity Pocket",
        metal_anchor_atom_lbl: "Oδ",
        non_metal_anchor_atom_lbl: "Oδ",
        non_metal_anchor_colors: ("#d97706", "#78350f"),
        bond_prefix: "Asp213",
        bond_suffix: "Oδ2–Mn²⁺",
        footer_bond_prefix: "Asp213 Oδ2–Mn²⁺",
        lower_legend: "● Mn²⁺ Cofactor  ● α/β-PO₄ P  ● Uracil N  ● Pyrophosphate/Ribose O⁻  ● Asp213 Oδ2",
        default_tpl_name: "1LZI_A",
        het_unit: "UDP/MN",
    },
    PdbPanelProfile {
        code_token: "1U19",
        upper_corners: [
            "● TM1–TM4 Helical Bundle (35–174)",
            "● Extracellular Plug (E2 Loop)",
            "● DRY / NPxxY Transducin Switch",
            "● TM7 Lys296 Retinal Pocket",
        ],
        lower_header: "Lower: 11-cis-Retinal Chromophore (RET A 1296, 20 Atoms) & Lys296–Nζ Schiff Base",
        pocket_banner: "Protonated Schiff Base (Lys296=C15) & Glu113 Counterion Pocket",
        metal_anchor_atom_lbl: "Anc",
        non_metal_anchor_atom_lbl: "Nζ",
        non_metal_anchor_colors: ("#2563eb", "#1e3a8a"),
        bond_prefix: "Lys296",
        bond_suffix: "Nζ=C15",
        footer_bond_prefix: "Lys296 Nζ=C15",
        lower_legend: "● Lys296 Nζ Schiff Base  ● β-Ionone Ring & Polyene C  ● TM3–TM7 Retinal Cavity",
        default_tpl_name: "1U19_A",
        het_unit: "RET",
    },
    PdbPanelProfile {
        code_token: "7LGU",
        upper_corners: [
            "● TM1–TM4 Core & Phe137 Wall",
            "● TM8–TM10 Anion Dipole",
            "● Gln97 / Arg399 Gate Counterions",
            "● TM10 Ser398–Cl⁻ Pocket",
        ],
        lower_header: "Lower: Bound Chloride Ion (CL A 801) & Ser398–Oγ Anion Coordination (3.54 Å)",
        pocket_banner: "TM3–TM10 Helical Dipole (Ser396–Leu397–Ser398) & Chloride Cavity",
        metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_colors: ("#dc2626", "#7f1d1d"),
        bond_prefix: "Ser398",
        bond_suffix: "Oγ–Cl⁻",
        footer_bond_prefix: "Ser398 Oγ–Cl⁻",
        lower_legend: "● Chloride Ion (Cl⁻ A 801)  ● Ser398 Oγ Donor  ● TM3–TM10 Helical Dipole Cavity",
        default_tpl_name: "7LGU Chain A",
        het_unit: "Cl⁻",
    },
    PdbPanelProfile {
        code_token: "7S9A",
        upper_corners: [
            "● TM1–TM4 Core & Phe101/Ala138 Wall",
            "● TM8–TM10 Anion Dipole (Met451)",
            "● Gln97 / Arg399 Gate Counterions",
            "● TM10 Ser398–Salicylate Pocket",
        ],
        lower_header: "Lower: Bound Salicylate Blocker (SAL A:801, 10 Atoms) & Ser398–Oγ Anchor (3.65 Å)",
        pocket_banner: "Dolphin Prestin Pocket: Phe101 / Ala138 / Val221 / Leu397 / Ser398 / Met451",
        metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_colors: ("#dc2626", "#7f1d1d"),
        bond_prefix: "Ser398",
        bond_suffix: "Oγ–SAL",
        footer_bond_prefix: "Ser398 Oγ–SAL",
        lower_legend: "● Salicylate C1–C7 (SAL A:801)  ● Carboxylate/Hydroxyl O⁻  ● Ser398 Oγ Anchor  ● TM3–TM10 Cavity",
        default_tpl_name: "7S9A Chain A",
        het_unit: "SAL",
    },
    PdbPanelProfile {
        code_token: "4Z39",
        upper_corners: [
            "● α1–α3 Disulfide Lock (Cys17–Cys44)",
            "● N-Term Rim (Arg4 / Thr6)",
            "● α4–α6 Core (Cys40–101 / Cys86–110)",
            "● Thr7/Thr27–GOL Binding Funnel",
        ],
        lower_header: "Lower: Bound Glycerol Ligand (GOL A 201, 6 Atoms) & Thr7/Thr27–Oγ1 Anchor",
        pocket_banner: "6-Cysteine OBP3 Hydrophobic (E)-β-Farnesene Cavity & Thr7/Thr27 Rim",
        metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_colors: ("#dc2626", "#7f1d1d"),
        bond_prefix: "Thr27",
        bond_suffix: "Oγ1–GOL",
        footer_bond_prefix: "Thr27 Oγ1–GOL",
        lower_legend: "● Glycerol C1–C3  ● Hydroxyl O1–O3  ● Thr27 Oγ1 H-Bond  ● 6-Cys Hydrophobic Funnel",
        default_tpl_name: "4Z39 Chain A",
        het_unit: "GOL",
    },
    PdbPanelProfile {
        code_token: "4DW1",
        upper_corners: [
            "● Head & Dorsal Fin (Cys Disulfides)",
            "● Left/Right Flipper Domains",
            "● TM1–TM2 Pore Vestibule",
            "● Orthosteric ATP Cleft (Arg298 / Lys316)",
        ],
        lower_header: "Lower: Bound ATP Agonist (ATP A 508, 31 Atoms) & Arg298–O2G Salt Bridge",
        pocket_banner: "P2X4 Orthosteric ATP Cleft (Arg298 / Lys316 / Asn296) & Pore-Gating Vestibule",
        metal_anchor_atom_lbl: "Anc",
        non_metal_anchor_atom_lbl: "NH2",
        non_metal_anchor_colors: ("#2563eb", "#1e3a8a"),
        bond_prefix: "Arg298",
        bond_suffix: "NH2–ATP",
        footer_bond_prefix: "Arg298 NH2–ATP",
        lower_legend: "● ATP Triphosphate P  ● Ribose/Phosphate O⁻  ● Adenine N  ● Arg298 NH2 Salt Bridge",
        default_tpl_name: "4DW1 Chain A",
        het_unit: "ATP",
    },
    PdbPanelProfile {
        code_token: "2Z7X",
        upper_corners: [
            "● LRR1–LRR6 N-Terminal Solenoid",
            "● LRR9–LRR12 Central Horseshoe (N248)",
            "● Lipid-Channel Rim (Phe312 / Ser317 ω₂)",
            "● Gln316–PLM Amide-Lipid Clamp",
        ],
        lower_header: "Lower: Bound Pam3CSK4 Lipid (PLM C 101, 17 Atoms) & Gln316–NE2 Clamp",
        pocket_banner: "TLR1 Hydrophobic Channel (Phe312 / Gln316 / Ser317 / Phe323) & TLR2 Interface",
        metal_anchor_atom_lbl: "Anc",
        non_metal_anchor_atom_lbl: "NE2",
        non_metal_anchor_colors: ("#2563eb", "#1e3a8a"),
        bond_prefix: "Gln316",
        bond_suffix: "NE2–PLM",
        footer_bond_prefix: "Gln316 NE2–PLM",
        lower_legend: "● Palmitoyl Acyl C1–C16  ● Ester/Amide O2  ● Gln316 NE2 H-Bond  ● TLR1 Lipid Channel",
        default_tpl_name: "2Z7X Chain B",
        het_unit: "PLM",
    },
    PdbPanelProfile {
        code_token: "5K5S",
        upper_corners: [
            "● VFT Lobe I–II Hinge (5K5S Chain A)",
            "● Structural Ca²⁺ Pocket (Asp234 / Ca²⁺ A 707)",
            "● L-Tryptophan Cleft (Ser147 / Ala168 / Ser170)",
            "● Orthosteric Counter-Ion (Glu297)",
        ],
        lower_header: "Lower: Bound L-Tryptophan (TRP A 701) + Ca²⁺ Clamp & Ser147–Oγ Anchor",
        pocket_banner: "CaSR VFT Cleft: Ser147 / Ala168 / Ser170 / Glu297 & Ca²⁺ A 707",
        metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_colors: ("#dc2626", "#7f1d1d"),
        bond_prefix: "Ser147",
        bond_suffix: "Oγ–TRP",
        footer_bond_prefix: "Ser147 Oγ–TRP",
        lower_legend: "● Ca²⁺ Ion  ● L-Tryptophan C  ● α-Amino N  ● Carboxylate O⁻  ● Ser147 Oγ",
        default_tpl_name: "5K5S Chain A",
        het_unit: "TRP/CA",
    },
    PdbPanelProfile {
        code_token: "4IG8",
        upper_corners: [
            "● OAS1 Core & dsRNA Cleft (Lys42 / Arg195)",
            "● Catalytic Triad (Asp75 / Asp77 / Asp148)",
            "● Dual-Metal Clamp (Mg²⁺ A 401/402)",
            "● 2'-dATP Donor Pocket (DTP A 403)",
        ],
        lower_header: "Lower: Active-Site 2'-dATP (DTP A 403) + Mg²⁺ A 401/402 & Asp148–Oδ2 Triad",
        pocket_banner: "OAS1 Catalytic Triad (Asp75 / Asp77 / Asp148) & dsRNA Activation Cleft",
        metal_anchor_atom_lbl: "Oδ",
        non_metal_anchor_atom_lbl: "Oδ",
        non_metal_anchor_colors: ("#dc2626", "#7f1d1d"),
        bond_prefix: "Asp148",
        bond_suffix: "Oδ2–Mg²⁺",
        footer_bond_prefix: "Asp148 Oδ2–Mg²⁺",
        lower_legend: "● Mg²⁺ Cofactors  ● Triphosphate P  ● Adenine N  ● Ribose/Phosphate O⁻  ● Asp148 Oδ2",
        default_tpl_name: "4IG8 Chain A",
        het_unit: "DTP/MG",
    },
    PdbPanelProfile {
        code_token: "7VUG",
        upper_corners: [
            "● TM1–TM4 Bundle & DRYIAV Switch",
            "● ECL2 Aromatic Lid (Trp166 / Trp170)",
            "● TM6–TM7 Pocket (Arg244 / Asn271)",
            "● Orthosteric Agonist (7ZQ R 401)",
        ],
        lower_header: "Lower: Active-Site Agonist (7ZQ R 401, 22 Atoms) & Arg244–NH2 Salt Bridge (2.22 Å)",
        pocket_banner: "GPR139 7TM Pocket: Arg244 / Asn271 / Trp170 / Ser267 & DRYIAV Switch",
        metal_anchor_atom_lbl: "Anc",
        non_metal_anchor_atom_lbl: "NH2",
        non_metal_anchor_colors: ("#2563eb", "#1e3a8a"),
        bond_prefix: "Arg244",
        bond_suffix: "NH2–7ZQ",
        footer_bond_prefix: "Arg244 NH2–7ZQ",
        lower_legend: "● Agonist C/Cl (7ZQ R 401)  ● Polar O/N  ● Arg244 NH2 Anchor  ● 7TM Aromatic Pocket",
        default_tpl_name: "7VUG Chain R",
        het_unit: "7ZQ",
    },
    PdbPanelProfile {
        code_token: "9YI4",
        upper_corners: [
            "● Cys-Loop Fold (C-X13-C, Loop C CC-)",
            "● Hydrophobic Pocket (Tyr39 / Tyr58)",
            "● Aromatic Wall (Trp122 / Phe124)",
            "● Ligand Clamp (Ala152 / Leu153 / Phe192)",
        ],
        lower_header: "Lower: CRT1 Subunit Interface & Progesterone (STR A:406) Hydrophobic Pocket",
        pocket_banner: "CRT1 ECD Pocket: Tyr39 / Tyr58 / Trp122 / Phe124 / Ala152 / Leu153 / Phe192",
        metal_anchor_atom_lbl: "Anc",
        non_metal_anchor_atom_lbl: "O",
        non_metal_anchor_colors: ("#0d9488", "#115e59"),
        bond_prefix: "Ala152",
        bond_suffix: "O–STR",
        footer_bond_prefix: "Ala152 O–STR C20",
        lower_legend: "● Progesterone C (STR A:406)  ● Polar O  ● Ala152 O Clamp  ● Hydrophobic Wall",
        default_tpl_name: "9YI4 Chain A",
        het_unit: "STR",
    },
    PdbPanelProfile {
        code_token: "1BYU",
        upper_corners: [
            "● P-Loop / Switch I (Thr24 Mg²⁺)",
            "● C-Term / Switch Core",
            "● Switch II (DTAGQE GTPase Motif)",
            "● G4/G5 Base Pocket (NKVD)",
        ],
        lower_header: "Lower: Active-Site GDP (28 Atoms) + Mg²⁺ A 221 & Thr24–Oγ1 Bond",
        pocket_banner: "P-Loop Walker A (GDGGTGKT) & Switch II (DTAGQE)",
        metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_atom_lbl: "Oγ",
        non_metal_anchor_colors: ("#dc2626", "#7f1d1d"),
        bond_prefix: "Thr24",
        bond_suffix: "Oγ1–Mg²⁺",
        footer_bond_prefix: "Mg²⁺–Oγ1",
        lower_legend: "● Mg²⁺  ● α/β-PO₄ P  ● Guanine N  ● Phosphate/Ribose O⁻  ● Thr24 Oγ1",
        default_tpl_name: "1BYU_A",
        het_unit: "GDP/MG",
    },
];

/// Resolves the curated non-heme PDB profile (if matched) and whether the structure is non-heme.
pub(crate) fn resolve_pdb_panel_profile(
    pdb: &SupervisedPdbStructure,
) -> (Option<&'static PdbPanelProfile>, bool) {
    let code_upper = pdb.template_pdb_code.to_ascii_uppercase();
    for prof in PDB_PANEL_PROFILES {
        if code_upper.contains(prof.code_token) {
            return (Some(prof), true);
        }
    }
    let has_gdp_gtp = pdb.het_atoms.iter().any(|h| {
        matches!(
            h.res_name.trim().to_ascii_uppercase().as_str(),
            "GDP" | "GTP" | "GNP" | "GSP"
        )
    });
    if has_gdp_gtp {
        if let Some(gtpase) = PDB_PANEL_PROFILES.iter().find(|p| p.code_token == "1BYU") {
            return (Some(gtpase), true);
        }
    }
    let has_fe_het = pdb.het_atoms.iter().any(|h| {
        h.atom_name.trim().eq_ignore_ascii_case("FE")
            || h.element.trim().eq_ignore_ascii_case("FE")
    });
    let is_non_heme = !has_fe_het && !code_upper.contains("1TQN") && !code_upper.contains("1BU7");
    (None, is_non_heme)
}

/// Returns `true` when `h` is a coordinated metal cofactor (`FE`, `MG`, `MN`, `ZN`, `CA`, `CU`, `NI`, `CO`)
/// without misclassifying amino-acid ligand alpha-carbons (`atom_name == "CA"`, `res_name == "TRP"`, `element == "C"`).
pub(crate) fn is_metal_het(h: &PdbHetAtom) -> bool {
    let atom_u = h.atom_name.trim().to_ascii_uppercase();
    let res_u = h.res_name.trim().to_ascii_uppercase();
    let elem_u = h.element.trim().to_ascii_uppercase();
    matches!(atom_u.as_str(), "FE" | "MG" | "MN" | "ZN" | "CU" | "NI" | "CO")
        || res_u == "CA"
        || matches!(
            elem_u.as_str(),
            "FE" | "MG" | "MN" | "ZN" | "CA" | "CU" | "NI" | "CO"
        )
}

/// Returns `true` when `h` is a coordinated metal cofactor or monoatomic halide ion (`CL`).
pub(crate) fn is_ion_or_metal_het(h: &PdbHetAtom) -> bool {
    is_metal_het(h)
        || h.atom_name.trim().eq_ignore_ascii_case("CL")
        || h.element.trim().eq_ignore_ascii_case("CL")
}

/// Canonical chemical symbol label for a rendered metal or halide ion sphere.
pub(crate) fn metal_ion_sphere_label(h: &PdbHetAtom) -> &'static str {
    let atom_u = h.atom_name.trim().to_ascii_uppercase();
    let res_u = h.res_name.trim().to_ascii_uppercase();
    let elem_u = h.element.trim().to_ascii_uppercase();
    if atom_u == "CL" || elem_u == "CL" {
        "Cl⁻"
    } else if atom_u == "FE" || elem_u == "FE" {
        "Fe"
    } else if atom_u == "MN" || elem_u == "MN" {
        "Mn"
    } else if res_u == "CA" || elem_u == "CA" {
        "Ca"
    } else if atom_u == "ZN" || elem_u == "ZN" {
        "Zn"
    } else if atom_u == "CU" || elem_u == "CU" {
        "Cu"
    } else if atom_u == "NI" || elem_u == "NI" {
        "Ni"
    } else if atom_u == "CO" || elem_u == "CO" {
        "Co"
    } else {
        "Mg"
    }
}

fn is_oxygen_het(h: &PdbHetAtom) -> bool {
    let elem_u = h.element.trim().to_ascii_uppercase();
    if !elem_u.is_empty() {
        elem_u == "O"
    } else {
        h.atom_name.trim().to_ascii_uppercase().starts_with('O')
    }
}

/// Computes the right-handed principal projection frame `(e1, e2, n)` for a 3D point cloud via
/// deterministic 3x3 symmetric cyclic Jacobi eigendecomposition of the centered covariance matrix.
///
/// Guarantees that elongated or planar non-nucleotide ligands (e.g., `PLM` palmitate, `RET`
/// retinal, `GOL` glycerol, `TRP` tryptophan) are always viewed along their two widest principal
/// axes instead of collapsing when aligned with the crystallographic Z-axis. Falls back cleanly
/// to `build_orthonormal_frame_3d` for `< 2` finite points or degenerate/isotropic clouds.
pub(crate) fn compute_principal_plane_3d(
    points: &[(f64, f64, f64)],
) -> ((f64, f64, f64), (f64, f64, f64), (f64, f64, f64)) {
    let finite: Vec<(f64, f64, f64)> = points
        .iter()
        .copied()
        .filter(|(x, y, z)| x.is_finite() && y.is_finite() && z.is_finite())
        .collect();
    if finite.len() < 2 {
        return build_orthonormal_frame_3d((1.0, 0.0, 0.0), (0.0, 1.0, 0.0));
    }
    let inv_n = 1.0 / (finite.len() as f64);
    let cx = finite.iter().map(|p| p.0).sum::<f64>() * inv_n;
    let cy = finite.iter().map(|p| p.1).sum::<f64>() * inv_n;
    let cz = finite.iter().map(|p| p.2).sum::<f64>() * inv_n;

    // Symmetric 3x3 covariance matrix `a`
    let mut a = [[0.0_f64; 3]; 3];
    for &(x, y, z) in &finite {
        let d = [x - cx, y - cy, z - cz];
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += d[r] * d[c];
            }
        }
    }
    let trace = a[0][0] + a[1][1] + a[2][2];
    if !trace.is_finite() || trace <= 1e-10 {
        return build_orthonormal_frame_3d((1.0, 0.0, 0.0), (0.0, 1.0, 0.0));
    }

    // Cyclic Jacobi diagonalization of symmetric 3x3 matrix `a`, accumulating eigenvectors in `v`.
    let mut v = [
        [1.0_f64, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _ in 0..24 {
        let mut max_off = 0.0_f64;
        for &(p, q) in &PAIRS {
            let apq = a[p][q];
            if apq.abs() > max_off {
                max_off = apq.abs();
            }
            if apq.abs() <= 1e-13 * trace {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for r in 0..3 {
                if r != p && r != q {
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
            }
            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }
        if max_off <= 1e-13 * trace {
            break;
        }
    }

    // Sort eigenpairs by descending eigenvalue (tie-break deterministically by index)
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| {
        crate::prng_util::cmp_f64_desc_nan_last(a[i][i], a[j][j]).then_with(|| i.cmp(&j))
    });
    let canon_col = |col: usize| -> (f64, f64, f64) {
        let mut vec = (v[0][col], v[1][col], v[2][col]);
        // Deterministic sign: make the largest-magnitude component positive
        let abs_v = [vec.0.abs(), vec.1.abs(), vec.2.abs()];
        let dominant = if abs_v[0] >= abs_v[1] && abs_v[0] >= abs_v[2] {
            vec.0
        } else if abs_v[1] >= abs_v[2] {
            vec.1
        } else {
            vec.2
        };
        if dominant < 0.0 {
            vec = (-vec.0, -vec.1, -vec.2);
        }
        vec
    };
    let u_vec = canon_col(order[0]);
    let v_vec = if a[order[1]][order[1]] > 1e-10 * trace {
        canon_col(order[1])
    } else {
        (0.0, 1.0, 0.0)
    };
    build_orthonormal_frame_3d(u_vec, v_vec)
}

/// Computes a bounded SVG pill width in pixels for a single-line label at `font_size_px`,
/// clamping cleanly into `[min_w, max_w]` so text never overflows or clips its pill frame.
pub(crate) fn fit_svg_pill_width(
    text: &str,
    font_size_px: f64,
    pad_x: f64,
    min_w: f64,
    max_w: f64,
) -> f64 {
    let char_count = text.chars().count() as f64;
    let est = char_count * font_size_px * 0.56 + pad_x * 2.0;
    let hi = max_w.max(min_w);
    finite_or(est, min_w).clamp(min_w, hi)
}

/// Fits a left-anchored and right-anchored corner label pair inside `max_pair_chars` total visible
/// characters so left and right SVG corner callouts never collide across the 440 px viewport width.
pub(crate) fn fit_corner_pair_labels(
    left: &str,
    right: &str,
    max_pair_chars: usize,
) -> (String, String) {
    let l_len = left.chars().count();
    let r_len = right.chars().count();
    if l_len + r_len <= max_pair_chars {
        return (left.to_string(), right.to_string());
    }
    let half = (max_pair_chars / 2).max(16);
    let (l_budget, r_budget) = if l_len <= half {
        (l_len, max_pair_chars.saturating_sub(l_len).max(16))
    } else if r_len <= half {
        (max_pair_chars.saturating_sub(r_len).max(16), r_len)
    } else {
        (half, max_pair_chars.saturating_sub(half).max(16))
    };
    (
        truncate_word_clean(left, l_budget),
        truncate_word_clean(right, r_budget),
    )
}

/// Renders Figure 5 Panel D (Upper 3D protein ribbon fold + Lower zoomed active-site cofactor
/// & anchor coordination viewport + crystallographic RMSD/TM/pocket footers) into `svg`.
pub(crate) fn render_fig5_panel_d_svg(
    svg: &mut String,
    pdb: &SupervisedPdbStructure,
    theme: &FigureStudyTheme,
) {
    let empty_lex = crate::taxon_italic_util::TaxonItalicLexicon::new();
    render_fig5_panel_d_svg_with_lex(svg, pdb, theme, &empty_lex);
}

pub(crate) fn render_fig5_panel_d_svg_with_lex(
    svg: &mut String,
    pdb: &SupervisedPdbStructure,
    theme: &FigureStudyTheme,
    taxon_lex: &crate::taxon_italic_util::TaxonItalicLexicon,
) {
    // --- Upper Sub-Viewport (`y = 526..806`): 3D Protein Ribbon Fold ---
    svg.push_str(
        r##"<rect x="1106" y="526" width="460" height="280" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>"##,
    );
    svg.push_str(&format!(
        r##"<text x="1118" y="544" font-size="9.4" font-weight="800" fill="#0f172a">{}</text>"##,
        taxon_lex.italicize_svg_xml(&theme.fig5_panel_d_upper_subtitle)
    ));

    let (profile_owned, is_non_heme) = if let Some(ref jp) = theme.pdb_panel_profile {
        (Some(jp.clone()), true)
    } else {
        let (static_opt, nh) = resolve_pdb_panel_profile(pdb);
        (static_opt.map(JsonPdbPanelProfile::from), nh)
    };
    let profile_opt = profile_owned.as_ref();
    let is_bacterial = theme.supp_s3_source.contains("Bacterial");

    let (cx0, cy0, cz0) = (
        finite_or(pdb.pocket_center_xyz.0, 0.0),
        finite_or(pdb.pocket_center_xyz.1, 0.0),
        finite_or(pdb.pocket_center_xyz.2, 0.0),
    );
    let rot_fold = |px: f64, py: f64, pz: f64| -> (f64, f64, f64) {
        let dx = px - cx0;
        let dy = py - cy0;
        let dz = pz - cz0;
        let cy_a = 28.0_f64.to_radians().cos();
        let sy_a = 28.0_f64.to_radians().sin();
        let cx_a = (-18.0_f64).to_radians().cos();
        let sx_a = (-18.0_f64).to_radians().sin();
        let x1 = dx * cy_a + dz * sy_a;
        let z1 = -dx * sy_a + dz * cy_a;
        let y2 = dy * cx_a - z1 * sx_a;
        let z2 = dy * sx_a + z1 * cx_a;
        (x1, y2, z2)
    };

    if !pdb.atoms.is_empty() {
        let rot_cas: Vec<(f64, f64, f64)> = pdb
            .atoms
            .iter()
            .map(|a| rot_fold(a.x, a.y, a.z))
            .collect();
        let max_span = rot_cas
            .iter()
            .filter(|(rx, ry, rz)| rx.is_finite() && ry.is_finite() && rz.is_finite())
            .map(|(rx, ry, _)| rx.abs().max(ry.abs()))
            .fold(10.0_f64, f64::max);
        let f_scale = 104.0 / max_span;
        let f_cx = 1336.0_f64;
        let f_cy = 674.0_f64;

        svg.push_str(&format!(
            r##"<circle cx="{:.1}" cy="{:.1}" r="28" fill="#fef3c7" fill-opacity="0.55" stroke="#f59e0b" stroke-width="1.0" stroke-dasharray="3,2"/>"##,
            f_cx, f_cy
        ));

        let mut z_prims: Vec<(f64, String)> = Vec::with_capacity(pdb.atoms.len() + 64);
        let is_ca_contiguous =
            |prev: &crate::supervisor::PdbCaAtom, next: &crate::supervisor::PdbCaAtom| {
                prev.chain_id == next.chain_id
                    && next.residue_seq > prev.residue_seq
                    && next.residue_seq <= prev.residue_seq + 2
                    && prev.x.is_finite()
                    && prev.y.is_finite()
                    && prev.z.is_finite()
                    && next.x.is_finite()
                    && next.y.is_finite()
                    && next.z.is_finite()
            };
        for i in 0..pdb.atoms.len().saturating_sub(1) {
            let a0 = &pdb.atoms[i];
            let a1 = &pdb.atoms[i + 1];
            if !is_ca_contiguous(a0, a1) {
                continue;
            }
            let p1 = rot_cas[i];
            let p2 = rot_cas[i + 1];
            let p0 = if i > 0 && is_ca_contiguous(&pdb.atoms[i - 1], a0) {
                rot_cas[i - 1]
            } else {
                p1
            };
            let p3 = if i + 2 < pdb.atoms.len() && is_ca_contiguous(a1, &pdb.atoms[i + 2]) {
                rot_cas[i + 2]
            } else {
                p2
            };

            let sx1 = f_cx + p1.0 * f_scale;
            let sy1 = f_cy + p1.1 * f_scale;
            let sx2 = f_cx + p2.0 * f_scale;
            let sy2 = f_cy + p2.1 * f_scale;
            let sx0 = f_cx + p0.0 * f_scale;
            let sy0 = f_cy + p0.1 * f_scale;
            let sx3 = f_cx + p3.0 * f_scale;
            let sy3 = f_cy + p3.1 * f_scale;

            let c1x = sx1 + (sx2 - sx0) / 6.0;
            let c1y = sy1 + (sy2 - sy0) / 6.0;
            let c2x = sx2 - (sx3 - sx1) / 6.0;
            let c2y = sy2 - (sy3 - sy1) / 6.0;

            let (col, sw, sop) = match a0.secondary_structure.as_str() {
                "SRS1_POCKET" => ("#7c3aed", 3.6, 0.96),
                "FG_LID" => ("#0284c7", 2.9, 0.90),
                "I_HELIX" => ("#059669", 3.8, 0.96),
                "CYS_LOOP" => ("#d97706", 3.8, 0.98),
                "L_HELIX" => ("#0d9488", 2.9, 0.90),
                "HELIX" => ("#64748b", 2.3, 0.72),
                "STRAND" => ("#94a3b8", 2.0, 0.68),
                _ => ("#cbd5e1", 1.35, 0.58),
            };
            let z_mid = 0.5 * (p1.2 + p2.2);
            z_prims.push((
                z_mid,
                format!(
                    r##"<path d="M {:.1} {:.1} C {:.1} {:.1}, {:.1} {:.1}, {:.1} {:.1}" fill="none" stroke="{}" stroke-width="{:.2}" stroke-opacity="{:.2}" stroke-linecap="round"/>"##,
                    sx1, sy1, c1x, c1y, c2x, c2y, sx2, sy2, col, sw, sop
                ),
            ));
        }

        // Buried 3D ligand + all metal/ion cofactors + catalytic anchor inside the 3D fold
        let rot_hets: Vec<(f64, f64, f64)> = pdb
            .het_atoms
            .iter()
            .map(|h| rot_fold(h.x, h.y, h.z))
            .collect();
        let nearest_ion_idx: Option<usize> = pdb.proximal_cys_sg.and_then(|(sgx, sgy, sgz, _, _)| {
            pdb.het_atoms
                .iter()
                .enumerate()
                .filter(|(_, h)| {
                    is_ion_or_metal_het(h) && h.x.is_finite() && h.y.is_finite() && h.z.is_finite()
                })
                .min_by(|(_, a), (_, b)| {
                    let da = (a.x - sgx).powi(2) + (a.y - sgy).powi(2) + (a.z - sgz).powi(2);
                    let db = (b.x - sgx).powi(2) + (b.y - sgy).powi(2) + (b.z - sgz).powi(2);
                    crate::prng_util::cmp_f64_asc_nan_last(da, db)
                })
                .map(|(i, _)| i)
        });
        for hi in 0..pdb.het_atoms.len() {
            let h = &pdb.het_atoms[hi];
            if !(h.x.is_finite() && h.y.is_finite() && h.z.is_finite()) {
                continue;
            }
            if is_ion_or_metal_het(h) {
                let pf = rot_hets[hi];
                let m_col = if h.atom_name.trim().eq_ignore_ascii_case("FE")
                    || h.element.trim().eq_ignore_ascii_case("FE")
                {
                    "#dc2626"
                } else {
                    "#10b981"
                };
                z_prims.push((
                    pf.2 + 0.5,
                    format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.6" fill="{}" stroke="#ffffff" stroke-width="1.2"/>"##,
                        f_cx + pf.0 * f_scale,
                        f_cy + pf.1 * f_scale,
                        m_col
                    ),
                ));
                if nearest_ion_idx == Some(hi) {
                    if let Some((sgx, sgy, sgz, _, _)) = pdb.proximal_cys_sg {
                        if sgx.is_finite() && sgy.is_finite() && sgz.is_finite() {
                            let ps = rot_fold(sgx, sgy, sgz);
                            z_prims.push((
                                0.5 * (pf.2 + ps.2),
                                format!(
                                    r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#eab308" stroke-width="2.4"/><circle cx="{:.1}" cy="{:.1}" r="3.4" fill="#eab308" stroke="#713f12" stroke-width="0.9"/>"##,
                                    f_cx + pf.0 * f_scale,
                                    f_cy + pf.1 * f_scale,
                                    f_cx + ps.0 * f_scale,
                                    f_cy + ps.1 * f_scale,
                                    f_cx + ps.0 * f_scale,
                                    f_cy + ps.1 * f_scale
                                ),
                            ));
                        }
                    }
                }
                continue;
            }
            for hj in (hi + 1)..pdb.het_atoms.len() {
                let h2 = &pdb.het_atoms[hj];
                if is_ion_or_metal_het(h2)
                    || !(h2.x.is_finite() && h2.y.is_finite() && h2.z.is_finite())
                {
                    continue;
                }
                let dx = h.x - h2.x;
                let dy = h.y - h2.y;
                let dz = h.z - h2.z;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                let bond_max = if is_non_heme { 1.78 } else { 1.68 };
                let bond_col = if is_non_heme { "#0284c7" } else { "#b91c1c" };
                if (1.15..=bond_max).contains(&d) {
                    let p1 = rot_hets[hi];
                    let p2 = rot_hets[hj];
                    z_prims.push((
                        0.5 * (p1.2 + p2.2),
                        format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.8"/>"##,
                            f_cx + p1.0 * f_scale,
                            f_cy + p1.1 * f_scale,
                            f_cx + p2.0 * f_scale,
                            f_cy + p2.1 * f_scale,
                            bond_col
                        ),
                    ));
                }
            }
        }

        z_prims.sort_by(|a, b| crate::prng_util::cmp_f64_asc_nan_last(a.0, b.0));
        for (_, elem) in z_prims {
            svg.push_str(&elem);
        }
    }

    let generic_short_code = pdb
        .template_pdb_code
        .split(" (")
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("PDB");
    let mut generic_het_res: Vec<String> = Vec::new();
    let mut generic_elems: Vec<String> = Vec::new();
    for h in &pdb.het_atoms {
        let r = h.res_name.trim().to_ascii_uppercase();
        if !r.is_empty() && !generic_het_res.iter().any(|x| x == &r) {
            generic_het_res.push(r);
        }
        let e = h.element.trim().to_ascii_uppercase();
        if !e.is_empty() && !generic_elems.iter().any(|x| x == &e) {
            generic_elems.push(e);
        }
    }
    let generic_het_label = if generic_het_res.is_empty() {
        "HET".to_string()
    } else {
        generic_het_res
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("/")
    };
    let generic_elem_legend = if generic_elems.is_empty() {
        "● Active-Site Backbone  ● Pocket Cavity".to_string()
    } else {
        generic_elems
            .iter()
            .take(5)
            .map(|e| format!("● {e}"))
            .collect::<Vec<_>>()
            .join("  ")
    };

    // Upper Viewport 4 corner legend callouts (collision-guarded across the 440 px span)
    let (raw_tl, raw_tr, raw_bl, raw_br) = if let Some(prof) = profile_opt {
        (
            prof.upper_corners[0].to_string(),
            prof.upper_corners[1].to_string(),
            prof.upper_corners[2].to_string(),
            prof.upper_corners[3].to_string(),
        )
    } else if is_non_heme {
        let anchor_corner = match pdb.proximal_cys_sg {
            Some((_, _, _, res_num, dist)) => {
                format!("● Anchor Res {res_num} ({:.2} Å)", finite_or(dist, 0.0))
            }
            None => format!("● {} HETATM Records", pdb.het_atoms.len()),
        };
        (
            format!("● Template {} Fold Core", generic_short_code),
            format!("● {} Cα Modeled Residues", pdb.atoms.len()),
            format!("● Active-Site Pocket ({})", generic_het_label),
            anchor_corner,
        )
    } else if is_bacterial {
        (
            "● SRS1 B'-Loop (BEB ω₂)".to_string(),
            "● F/G Substrate Lid".to_string(),
            "● I-Helix O₂ Groove (AGHETTS)".to_string(),
            "● Cys-Loop (FGNGQRACIG)".to_string(),
        )
    } else {
        (
            "● SRS1 B'-Loop (BEB ω₂)".to_string(),
            "● F/G Substrate Lid".to_string(),
            "● I-Helix O₂ Groove (AGFETSS)".to_string(),
            "● Cys-Loop (PFGDGPRNCIG)".to_string(),
        )
    };
    let (tl, tr) = fit_corner_pair_labels(&raw_tl, &raw_tr, 84);
    let (bl, br) = fit_corner_pair_labels(&raw_bl, &raw_br, 84);
    svg.push_str(&format!(
        r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">{}</text>"##,
        xml_esc(&tl)
    ));
    svg.push_str(&format!(
        r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">{}</text>"##,
        xml_esc(&tr)
    ));
    svg.push_str(&format!(
        r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">{}</text>"##,
        xml_esc(&bl)
    ));
    svg.push_str(&format!(
        r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">{}</text>"##,
        xml_esc(&br)
    ));

    // --- Lower Sub-Viewport (`y = 814..1062`): Zoomed Active-Site Cofactor + Anchor Bond ---
    svg.push_str(
        r##"<rect x="1106" y="814" width="460" height="248" rx="6" fill="#fffbeb" fill-opacity="0.45" stroke="#cbd5e1" stroke-width="1.1"/>"##,
    );
    if is_non_heme {
        let lower_hdr = if let Some(prof) = profile_opt {
            prof.lower_header.to_string()
        } else {
            let anchor_hdr = match pdb.proximal_cys_sg {
                Some((_, _, _, res_num, _)) => format!(" & Anchor Res {res_num}"),
                None => String::new(),
            };
            format!(
                "Lower: Active-Site {} ({} Atoms) — {}{}",
                generic_het_label,
                pdb.het_atoms.len(),
                generic_short_code,
                anchor_hdr
            )
        };
        svg.push_str(&format!(
            r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">{}</text>"##,
            xml_esc(&truncate_word_clean(&lower_hdr, 78))
        ));

        let finite_hets: Vec<(usize, &PdbHetAtom)> = pdb
            .het_atoms
            .iter()
            .enumerate()
            .filter(|(_, h)| h.x.is_finite() && h.y.is_finite() && h.z.is_finite())
            .collect();

        let h_cx = 1332.0_f64;
        let h_cy = 948.0_f64;

        let raw_banner = if let Some(prof) = profile_opt {
            prof.pocket_banner.to_string()
        } else {
            format!(
                "Binding Pocket: {} ({}) | {} HETATMs",
                generic_het_label,
                generic_short_code,
                pdb.het_atoms.len()
            )
        };
        let banner_fit = truncate_word_clean(&raw_banner, 80);
        let banner_w = fit_svg_pill_width(&banner_fit, 8.0, 12.0, 260.0, 444.0);
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="844" width="{:.1}" height="20" rx="10" fill="#e0f2fe" fill-opacity="0.82" stroke="#0284c7" stroke-width="1.1" stroke-dasharray="4,2.5"/>"##,
            h_cx - 0.5 * banner_w,
            banner_w
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="857" text-anchor="middle" font-size="8.0" font-weight="800" fill="#0369a1">{}</text>"##,
            h_cx,
            xml_esc(&banner_fit)
        ));

        if finite_hets.is_empty() {
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#64748b">Apo Active-Site Pocket (No Co-Crystallized HETATM Ligand)</text>"##,
                h_cx, h_cy
            ));
        } else {
            let find_het = |nm: &str| -> Option<(f64, f64, f64)> {
                finite_hets
                    .iter()
                    .find(|(_, h)| h.atom_name.trim().eq_ignore_ascii_case(nm))
                    .map(|(_, h)| (h.x, h.y, h.z))
            };
            let inv_n = 1.0 / (finite_hets.len() as f64);
            let c_het = (
                finite_hets.iter().map(|(_, h)| h.x).sum::<f64>() * inv_n,
                finite_hets.iter().map(|(_, h)| h.y).sum::<f64>() * inv_n,
                finite_hets.iter().map(|(_, h)| h.z).sum::<f64>() * inv_n,
            );
            let dot3 = |a: (f64, f64, f64), b: (f64, f64, f64)| -> f64 {
                a.0 * b.0 + a.1 * b.1 + a.2 * b.2
            };

            // Use canonical purine nucleotide plane when PB/PA + N9/C4 + O6/N7 are all present;
            // otherwise compute exact 3x3 covariance PCA principal axes so elongated/planar ligands
            // never foreshorten along the crystallographic Z-axis.
            let (e1, p2, _) = match (
                find_het("PB").or_else(|| find_het("PA")),
                find_het("N9").or_else(|| find_het("C4")),
                find_het("O6").or_else(|| find_het("N7")),
            ) {
                (Some(p_ref), Some(b_ref), Some(r_ref)) => build_orthonormal_frame_3d(
                    (b_ref.0 - p_ref.0, b_ref.1 - p_ref.1, b_ref.2 - p_ref.2),
                    (r_ref.0 - p_ref.0, r_ref.1 - p_ref.1, r_ref.2 - p_ref.2),
                ),
                _ => {
                    let pts: Vec<(f64, f64, f64)> =
                        finite_hets.iter().map(|(_, h)| (h.x, h.y, h.z)).collect();
                    compute_principal_plane_3d(&pts)
                }
            };

            let uv_raw: Vec<(f64, f64)> = finite_hets
                .iter()
                .map(|(_, h)| {
                    let r = (h.x - c_het.0, h.y - c_het.1, h.z - c_het.2);
                    (dot3(r, e1), dot3(r, p2))
                })
                .collect();
            let max_u = uv_raw.iter().map(|p| p.0.abs()).fold(2.0_f64, f64::max);
            let max_v = uv_raw.iter().map(|p| p.1.abs()).fold(2.0_f64, f64::max);
            let h_scale = (145.0 / max_u).min(56.0 / max_v).clamp(10.0, 26.0);
            let proj_lig = |px: f64, py: f64, pz: f64| -> (f64, f64) {
                let r = (px - c_het.0, py - c_het.1, pz - c_het.2);
                (h_cx + dot3(r, e1) * h_scale, h_cy - dot3(r, p2) * h_scale)
            };
            let het_xy: Vec<(f64, f64)> = finite_hets
                .iter()
                .map(|(_, h)| proj_lig(h.x, h.y, h.z))
                .collect();

            // 1. Ligand covalent bonds (C-C, C-N, C-O, P-O)
            for i in 0..finite_hets.len() {
                let hi = finite_hets[i].1;
                if is_ion_or_metal_het(hi) {
                    continue;
                }
                for j in (i + 1)..finite_hets.len() {
                    let hj = finite_hets[j].1;
                    if is_ion_or_metal_het(hj) {
                        continue;
                    }
                    let dx = hi.x - hj.x;
                    let dy = hi.y - hj.y;
                    let dz = hi.z - hj.z;
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if (1.15..=1.78).contains(&d) {
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#334155" stroke-width="2.2" stroke-linecap="round"/>"##,
                            het_xy[i].0, het_xy[i].1, het_xy[j].0, het_xy[j].1
                        ));
                    }
                }
            }

            // 2. Metal coordination bonds (across ALL metal cofactors, e.g., dual-Mg2+ OAS1 4IG8 & multi-Ca2+ CaSR 5K5S)
            let metal_indices: Vec<usize> = finite_hets
                .iter()
                .enumerate()
                .filter(|(_, (_, h))| is_metal_het(h))
                .map(|(idx, _)| idx)
                .collect();
            for &m_idx in &metal_indices {
                let m_atom = finite_hets[m_idx].1;
                let m_xy = het_xy[m_idx];
                svg.push_str(&format!(
                    r##"<line x1="{:.1}" y1="864" x2="{:.1}" y2="{:.1}" stroke="#0284c7" stroke-width="1.3" stroke-dasharray="2.5,2.5"/>"##,
                    h_cx,
                    m_xy.0,
                    m_xy.1 - 7.5
                ));
                for (oi, (_, ha)) in finite_hets.iter().enumerate() {
                    if oi == m_idx || is_ion_or_metal_het(ha) || !is_oxygen_het(ha) {
                        continue;
                    }
                    let dx = m_atom.x - ha.x;
                    let dy = m_atom.y - ha.y;
                    let dz = m_atom.z - ha.z;
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if d <= 2.65 {
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#10b981" stroke-width="2.0" stroke-dasharray="3,2"/>"##,
                            m_xy.0, m_xy.1, het_xy[oi].0, het_xy[oi].1
                        ));
                    }
                }
            }

            // 2b. Proximal active-site anchor atom connected to nearest metal cofactor (or ligand centroid)
            let mut anchor_pill_info: Option<(f64, f64, usize, f64)> = None;
            if let Some((sgx, sgy, sgz, cys_num, mg_dist)) = pdb.proximal_cys_sg {
                if sgx.is_finite() && sgy.is_finite() && sgz.is_finite() {
                    let og_raw = proj_lig(sgx, sgy, sgz);
                    let ox = finite_or(og_raw.0, 1210.0).clamp(1136.0, 1290.0);
                    let oy = finite_or(og_raw.1, 948.0).clamp(868.0, 996.0);
                    let nearest_metal = metal_indices.iter().copied().min_by(|&a, &b| {
                        let ha = finite_hets[a].1;
                        let hb = finite_hets[b].1;
                        let da = (ha.x - sgx).powi(2) + (ha.y - sgy).powi(2) + (ha.z - sgz).powi(2);
                        let db = (hb.x - sgx).powi(2) + (hb.y - sgy).powi(2) + (hb.z - sgz).powi(2);
                        crate::prng_util::cmp_f64_asc_nan_last(da, db)
                    });
                    if let Some(m_idx) = nearest_metal {
                        let m_xy = het_xy[m_idx];
                        let anchor_circ_lbl = profile_opt
                            .map(|p| p.metal_anchor_atom_lbl.as_str())
                            .unwrap_or("Anc");
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="3.2"/>"##,
                            m_xy.0, m_xy.1, ox, oy
                        ));
                        svg.push_str(&format!(
                            r##"<circle cx="{:.1}" cy="{:.1}" r="6.0" fill="#eab308" stroke="#713f12" stroke-width="1.2"/>"##,
                            ox, oy
                        ));
                        svg.push_str(&format!(
                            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.0" font-weight="900" fill="#422006">{}</text>"##,
                            ox,
                            oy + 2.2,
                            xml_esc(anchor_circ_lbl)
                        ));
                    } else {
                        let (atom_lbl, (a_fill, a_stroke)) = profile_opt
                            .map(|p| {
                                (
                                    p.non_metal_anchor_atom_lbl.as_str(),
                                    (
                                        p.non_metal_anchor_colors.0.as_str(),
                                        p.non_metal_anchor_colors.1.as_str(),
                                    ),
                                )
                            })
                            .unwrap_or(("Anc", ("#d97706", "#78350f")));
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="2.6" stroke-dasharray="3,2"/>"##,
                            h_cx, h_cy, ox, oy
                        ));
                        svg.push_str(&format!(
                            r##"<circle cx="{:.1}" cy="{:.1}" r="6.2" fill="{}" stroke="{}" stroke-width="1.2"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.0" font-weight="900" fill="#ffffff">{}</text>"##,
                            ox,
                            oy,
                            a_fill,
                            a_stroke,
                            ox,
                            oy + 2.2,
                            xml_esc(atom_lbl)
                        ));
                    }
                    anchor_pill_info = Some((ox, oy, cys_num, finite_or(mg_dist, 0.0)));
                }
            }

            // 3. Non-metal ligand atom spheres (`P`, `N`, `O`, `C`)
            for (idx, (_, h)) in finite_hets.iter().enumerate() {
                if is_ion_or_metal_het(h) {
                    continue;
                }
                let (ax, ay) = het_xy[idx];
                let elem_u = h.element.trim().to_ascii_uppercase();
                let atom_u = h.atom_name.trim().to_ascii_uppercase();
                if elem_u == "P" || (elem_u.is_empty() && atom_u.starts_with('P')) {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="5.4" fill="#f97316" stroke="#7c2d12" stroke-width="1.0"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.2" font-weight="900" fill="#ffffff">P</text>"##,
                        ax, ay, ax, ay + 2.1
                    ));
                } else if elem_u == "N" || (elem_u.is_empty() && atom_u.starts_with('N')) {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.1" fill="#2563eb" stroke="#ffffff" stroke-width="0.9"/>"##,
                        ax, ay
                    ));
                } else if is_oxygen_het(h) {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.0" fill="#dc2626" stroke="#ffffff" stroke-width="0.9"/>"##,
                        ax, ay
                    ));
                } else {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="2.7" fill="#475569"/>"##,
                        ax, ay
                    ));
                }
            }

            // 4. ALL metal & halide ion spheres (`MG`, `MN`, `CA`, `ZN`, `CL`, `CU`, `NI`, `CO`, `FE`)
            for (idx, (_, ion_atom)) in finite_hets.iter().enumerate() {
                if !is_ion_or_metal_het(ion_atom) {
                    continue;
                }
                let (mx, my) = het_xy[idx];
                let metal_lbl = metal_ion_sphere_label(ion_atom);
                let rad = if metal_lbl == "Cl⁻" { 8.4 } else { 7.2 };
                svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#10b981" stroke="#064e3b" stroke-width="1.3"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.6" font-weight="900" fill="#ffffff">{}</text>"##,
                    mx,
                    my,
                    rad,
                    mx,
                    my + 2.3,
                    xml_esc(metal_lbl)
                ));
            }

            // 5. Dynamic-width anchor distance callout pill (clamped strictly inside `[1114, 1558]`)
            if let Some((ox, oy, cys_num, mg_dist)) = anchor_pill_info {
                let ly = 1020.0_f64;
                let bond_lbl = if let Some(prof) = profile_opt {
                    format!(
                        "{} (ORF {}) {} = {:.2} Å",
                        prof.bond_prefix, cys_num, prof.bond_suffix, mg_dist
                    )
                } else {
                    format!("Anchor (ORF {})–{} = {:.2} Å", cys_num, generic_het_label, mg_dist)
                };
                let bond_fit = truncate_word_clean(&bond_lbl, 46);
                let pill_w = fit_svg_pill_width(&bond_fit, 8.0, 8.0, 176.0, 260.0);
                let bx = (ox + 12.0).clamp(1116.0, (1558.0 - pill_w).max(1116.0));
                svg.push_str(&format!(
                    r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="1.1" stroke-dasharray="2,2"/>"##,
                    ox,
                    oy + 6.0,
                    (bx + 40.0).min(bx + pill_w - 8.0),
                    ly - 10.0
                ));
                svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="20" rx="4" fill="#fef3c7" stroke="#d97706" stroke-width="1.1"/>"##,
                    bx,
                    ly - 10.0,
                    pill_w
                ));
                svg.push_str(&format!(
                    r##"<text x="{:.1}" y="{:.1}" font-size="8.0" font-weight="800" fill="#92400e">{}</text>"##,
                    bx + 6.0,
                    ly + 3.0,
                    xml_esc(&bond_fit)
                ));
            }
        }

        let lower_legend = if let Some(prof) = profile_opt {
            prof.lower_legend.to_string()
        } else {
            let anchor_suffix = if pdb.proximal_cys_sg.is_some() {
                "  ● Anchor"
            } else {
                ""
            };
            format!("{}{}", generic_elem_legend, anchor_suffix)
        };
        svg.push_str(&format!(
            r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">{}</text>"##,
            xml_esc(&truncate_word_clean(&lower_legend, 88))
        ));
    } else {
        if is_bacterial {
            svg.push_str(
                r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Active-Site Fe³⁺–Protoporphyrin IX (HEM A 999, 43 Atoms) &amp; Cys400–Sγ</text>"##,
            );
        } else {
            svg.push_str(
                r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Active-Site Fe³⁺–Protoporphyrin IX (HEM A 508, 43 Atoms) &amp; Cys–Sγ Bond</text>"##,
            );
        }

        if !pdb.het_atoms.is_empty() {
            let find_het = |nm: &str| -> Option<(f64, f64, f64)> {
                pdb.het_atoms
                    .iter()
                    .find(|h| {
                        h.atom_name == nm && h.x.is_finite() && h.y.is_finite() && h.z.is_finite()
                    })
                    .map(|h| (h.x, h.y, h.z))
            };
            let fe = find_het("FE").unwrap_or((cx0, cy0, cz0));
            let na = find_het("NA").unwrap_or((fe.0 + 2.0, fe.1, fe.2));
            let nc = find_het("NC").unwrap_or((fe.0 - 2.0, fe.1, fe.2));
            let nb = find_het("NB").unwrap_or((fe.0, fe.1 + 2.0, fe.2));
            let nd = find_het("ND").unwrap_or((fe.0, fe.1 - 2.0, fe.2));

            let dot3 = |a: (f64, f64, f64), b: (f64, f64, f64)| -> f64 {
                a.0 * b.0 + a.1 * b.1 + a.2 * b.2
            };
            let (e1, p2, mut n_vec) = build_orthonormal_frame_3d(
                (na.0 - nc.0, na.1 - nc.1, na.2 - nc.2),
                (nb.0 - nd.0, nb.1 - nd.1, nb.2 - nd.2),
            );
            if let Some((sgx, sgy, sgz, _, _)) = pdb.proximal_cys_sg {
                if sgx.is_finite() && sgy.is_finite() && sgz.is_finite() {
                    let sg_rel = (sgx - fe.0, sgy - fe.1, sgz - fe.2);
                    if dot3(sg_rel, n_vec) > 0.0 {
                        n_vec = (-n_vec.0, -n_vec.1, -n_vec.2);
                    }
                }
            }

            // Perspective-tilted porphyrin camera (50° tilt so tetrapyrrole plane & Fe-Sγ bond are crisp)
            let tilt = 50.0_f64.to_radians();
            let c_t = tilt.cos();
            let s_t = tilt.sin();
            let h_cx = 1332.0_f64;
            let h_cy = 950.0_f64;
            let h_scale = 14.8_f64;

            let proj_hem = |px: f64, py: f64, pz: f64| -> (f64, f64) {
                let r = (px - fe.0, py - fe.1, pz - fe.2);
                let u = dot3(r, e1);
                let v = dot3(r, p2) * c_t - dot3(r, n_vec) * s_t;
                (h_cx + u * h_scale, h_cy + v * h_scale)
            };

            let distal_lbl = if is_bacterial {
                "Distal O₂ & Substrate Cavity (I-Helix AGHETTS)"
            } else {
                "Distal O₂ & Allelochemical Cavity (I-Helix AGFETSS)"
            };
            let distal_w = fit_svg_pill_width(distal_lbl, 8.2, 12.0, 260.0, 440.0);
            svg.push_str(&format!(
                r##"<rect x="{:.1}" y="844" width="{:.1}" height="20" rx="10" fill="#e0f2fe" fill-opacity="0.82" stroke="#0284c7" stroke-width="1.1" stroke-dasharray="4,2.5"/>"##,
                h_cx - 0.5 * distal_w,
                distal_w
            ));
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="857" text-anchor="middle" font-size="8.2" font-weight="800" fill="#0369a1">{}</text>"##,
                h_cx,
                xml_esc(distal_lbl)
            ));
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="865" x2="{:.1}" y2="{:.1}" stroke="#0284c7" stroke-width="1.5" stroke-dasharray="2.5,2.5"/>"##,
                h_cx,
                h_cx,
                h_cy - 8.5
            ));

            let het_xy: Vec<(f64, f64)> = pdb
                .het_atoms
                .iter()
                .map(|h| proj_hem(h.x, h.y, h.z))
                .collect();

            // 1. Porphyrin covalent C-C, C-N, C-O bonds
            for i in 0..pdb.het_atoms.len() {
                if pdb.het_atoms[i].atom_name == "FE" {
                    continue;
                }
                for j in (i + 1)..pdb.het_atoms.len() {
                    if pdb.het_atoms[j].atom_name == "FE" {
                        continue;
                    }
                    let dx = pdb.het_atoms[i].x - pdb.het_atoms[j].x;
                    let dy = pdb.het_atoms[i].y - pdb.het_atoms[j].y;
                    let dz = pdb.het_atoms[i].z - pdb.het_atoms[j].z;
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if (1.15..=1.68).contains(&d) {
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#334155" stroke-width="2.3" stroke-linecap="round"/>"##,
                            het_xy[i].0, het_xy[i].1, het_xy[j].0, het_xy[j].1
                        ));
                    }
                }
            }

            // 2. Four equatorial Fe···Npyrrole coordination bonds (`NA`, `NB`, `NC`, `ND`)
            let fe_xy = proj_hem(fe.0, fe.1, fe.2);
            for (idx, h) in pdb.het_atoms.iter().enumerate() {
                if matches!(h.atom_name.as_str(), "NA" | "NB" | "NC" | "ND") {
                    svg.push_str(&format!(
                        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#2563eb" stroke-width="1.9" stroke-dasharray="3,2"/>"##,
                        fe_xy.0, fe_xy.1, het_xy[idx].0, het_xy[idx].1
                    ));
                }
            }

            // 3. Proximal Cys-Sγ axial heme-thiolate coordination bond
            if let Some((sgx, sgy, sgz, cys_num, fe_sg_dist)) = pdb.proximal_cys_sg {
                let sg_xy = proj_hem(sgx, sgy, sgz);
                let sx_clamped = finite_or(sg_xy.0, fe_xy.0).clamp(1124.0, 1548.0);
                let sy_clamped = finite_or(sg_xy.1, fe_xy.1 + 36.0)
                    .max(fe_xy.1 + 30.0)
                    .min(1038.0);
                let cys_lbl = if is_bacterial {
                    format!(
                        "Cys400 (ORF Cys{}) Sγ–Fe³⁺ = {:.2} Å",
                        cys_num,
                        finite_or(fe_sg_dist, 0.0)
                    )
                } else {
                    format!(
                        "Cys{} Sγ–Fe³⁺ = {:.2} Å (Thiolate)",
                        cys_num,
                        finite_or(fe_sg_dist, 0.0)
                    )
                };
                let pill_w = fit_svg_pill_width(&cys_lbl, 8.2, 8.0, 194.0, 240.0).round();
                let pill_x = if sx_clamped + 16.0 + pill_w <= 1558.0 {
                    sx_clamped + 16.0
                } else {
                    (sx_clamped - 16.0 - pill_w).clamp(1118.0, (1558.0 - pill_w).max(1118.0))
                };
                svg.push_str(&format!(
                    r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="3.4"/>"##,
                    fe_xy.0, fe_xy.1, sx_clamped, sy_clamped
                ));
                svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="6.2" fill="#eab308" stroke="#713f12" stroke-width="1.3"/>"##,
                    sx_clamped, sy_clamped
                ));
                svg.push_str(&format!(
                    r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.8" font-weight="900" fill="#422006">Sγ</text>"##,
                    sx_clamped,
                    sy_clamped + 2.4
                ));
                svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="{:.0}" height="20" rx="4" fill="#fef3c7" stroke="#d97706" stroke-width="1.1"/>"##,
                    pill_x,
                    sy_clamped - 10.0,
                    pill_w
                ));
                svg.push_str(&format!(
                    r##"<text x="{:.1}" y="{:.1}" font-size="8.0" font-weight="800" fill="#92400e">{}</text>"##,
                    pill_x + 6.0,
                    sy_clamped + 3.0,
                    xml_esc(&cys_lbl)
                ));
            }

            // 4. Atom spheres (`C`, `N`, `O`, `FE`)
            for (idx, h) in pdb.het_atoms.iter().enumerate() {
                let (ax, ay) = het_xy[idx];
                if h.atom_name == "FE" {
                    continue;
                } else if matches!(h.atom_name.as_str(), "NA" | "NB" | "NC" | "ND") {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.4" fill="#2563eb" stroke="#ffffff" stroke-width="1.0"/>"##,
                        ax, ay
                    ));
                } else if is_oxygen_het(h) {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="0.9"/>"##,
                        ax, ay
                    ));
                } else {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="2.5" fill="#475569"/>"##,
                        ax, ay
                    ));
                }
            }
            svg.push_str(&format!(
                r##"<circle cx="{:.1}" cy="{:.1}" r="7.4" fill="#dc2626" stroke="#7f1d1d" stroke-width="1.4"/>"##,
                fe_xy.0, fe_xy.1
            ));
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.8" font-weight="900" fill="#ffffff">Fe</text>"##,
                fe_xy.0,
                fe_xy.1 + 2.4
            ));
            svg.push_str(
                r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● Fe³⁺  ● Pyrrole N (NA–ND)  ● Propionate O⁻  ● Thiolate Sγ</text>"##,
            );
        }
    }

    let (tpl_name, het_unit) = if let Some(prof) = profile_opt {
        (
            pdb.template_pdb_code
                .split(" (")
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(prof.default_tpl_name.as_str()),
            prof.het_unit.as_str(),
        )
    } else if is_non_heme {
        (generic_short_code, generic_het_label.as_str())
    } else if is_bacterial {
        ("1BU7_A (1.65 Å)", "HEM")
    } else {
        (
            pdb.template_pdb_code
                .split(" (")
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("1TQN_A"),
            "HET",
        )
    };
    let tpl_footer = format!(
        "Template {} | {} Cα + {} {} | Kabsch RMSD = {:.3} Å | TM = {:.4}",
        tpl_name,
        pdb.atoms.len(),
        pdb.het_atoms.len(),
        het_unit,
        finite_or(pdb.kabsch_rmsd_angstrom, 0.0),
        finite_or(pdb.tm_score, 0.0)
    );
    svg.push_str(&format!(
        r##"<text x="1336" y="1080" text-anchor="middle" font-size="8.8" font-weight="800" fill="#0f172a">{}</text>"##,
        xml_esc(&tpl_footer)
    ));
    let bond_part = match pdb.proximal_cys_sg {
        Some(p) => {
            let d = finite_or(p.4, 0.0);
            if let Some(prof) = profile_opt {
                format!(" | {} = {:.2} Å", prof.footer_bond_prefix, d)
            } else if is_non_heme {
                format!(" | Anchor Res {} = {:.2} Å", p.3, d)
            } else {
                format!(" | Fe–Sγ = {:.2} Å", d)
            }
        }
        None => String::new(),
    };
    let bond_footer = format!(
        "Active-Site Pocket Volume = {:.1} Å³{} | Affinity = {:.2} kcal/mol",
        finite_or(pdb.pocket_volume_a3, 0.0),
        bond_part,
        finite_or(pdb.docking_affinity_kcal_mol, 0.0)
    );
    svg.push_str(&format!(
        r##"<text x="1336" y="1096" text-anchor="middle" font-size="8.6" fill="#475569">{}</text>"##,
        xml_esc(&bond_footer)
    ));
}

/// Resolved Supplemental Figure S1 coding-ortholog motif & annotation specification.
#[derive(Debug, Clone)]
pub(crate) struct SuppS1Profile {
    pub(crate) motifs: Vec<String>,
    pub(crate) strip_heme_motifs: bool,
    pub(crate) strip_gxgxxg_motifs: bool,
    pub(crate) strip_his_motifs: bool,
    pub(crate) feature_id: String,
    pub(crate) feature_label: String,
    pub(crate) feature_description: String,
    pub(crate) status_window_suffix: String,
}

fn motifs_vec(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

fn contains_token_upper(hay_upper: &str, token_upper: &str) -> bool {
    let hb = hay_upper.as_bytes();
    let tb = token_upper.as_bytes();
    if tb.is_empty() || tb.len() > hb.len() {
        return false;
    }
    let mut start = 0usize;
    while start + tb.len() <= hb.len() {
        if let Some(rel) = hay_upper[start..].find(token_upper) {
            let pos = start + rel;
            let end = pos + tb.len();
            let left_ok = pos == 0 || !hb[pos - 1].is_ascii_alphanumeric();
            let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
            start = pos + 1;
        } else {
            break;
        }
    }
    false
}

fn contains_prefix_token_upper(hay_upper: &str, prefix_upper: &str) -> bool {
    let hb = hay_upper.as_bytes();
    let pb = prefix_upper.as_bytes();
    if pb.is_empty() || pb.len() > hb.len() {
        return false;
    }
    let mut start = 0usize;
    while start + pb.len() <= hb.len() {
        if let Some(rel) = hay_upper[start..].find(prefix_upper) {
            let pos = start + rel;
            let left_ok = pos == 0 || !hb[pos - 1].is_ascii_alphanumeric();
            if left_ok {
                return true;
            }
            start = pos + 1;
        } else {
            break;
        }
    }
    false
}

/// Resolves the exact Supplemental Figure S1 focal motif & annotation metadata for any legacy or
/// declarative study theme. Prevents non-CYP450 studies (`PHO84/PiPT`, `ABO`, `TLR1`, `CASR`,
/// `OAS1`, and novel declarative gene families) from ever falling through to `CYP450-HEME`.
pub(crate) fn resolve_supp_s1_profile(
    theme: &FigureStudyTheme,
    is_bacterial: bool,
    is_universal_ae: bool,
) -> SuppS1Profile {
    if let Some(ref jp) = theme.supp_s1_profile {
        return SuppS1Profile {
            motifs: jp.motifs.clone(),
            strip_heme_motifs: jp.strip_heme_motifs,
            strip_gxgxxg_motifs: jp.strip_gxgxxg_motifs,
            strip_his_motifs: jp.strip_his_motifs,
            feature_id: jp.feature_id.clone(),
            feature_label: jp.feature_label.clone(),
            feature_description: jp.feature_description.clone(),
            status_window_suffix: jp.status_window_suffix.clone(),
        };
    }
    let hay = format!(
        "{} {} {}",
        theme.supp_s1_title, theme.supp_s1_source, theme.supp_s1_fasta_name
    )
    .to_ascii_uppercase();
    let has_tok = |t: &str| contains_token_upper(&hay, t);
    let has_pfx = |p: &str| contains_prefix_token_upper(&hay, p);

    if is_bacterial && (has_pfx("CYP") || has_tok("P450") || has_tok("1BU7")) {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "FGNGQRACIG", "GQRACIG", "GQRAC", "GNGQR", "QRACI", "ACIGQ", "FGNGQ", "GPRLC",
                "FGDGP",
            ]),
            strip_heme_motifs: false,
            strip_gxgxxg_motifs: false,
            strip_his_motifs: false,
            feature_id: "CYP450-HEME".to_string(),
            feature_label: "Bacterial P450 Heme-Thiolate Cys-Loop (FGNGQRACIG)".to_string(),
            feature_description:
                "Proximal Cys400 axial thiolate coordinating catalytic Fe3+ (1BU7 2.38 A)".to_string(),
            status_window_suffix: "Heme-Thiolate Signature Window".to_string(),
        };
    }
    if has_pfx("COL4") || has_tok("1LI1") {
        return SuppS1Profile {
            motifs: motifs_vec(&["HSQTT", "GYLLV", "SFLFV", "GPPGP", "GFPGP"]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: false,
            feature_id: "COL4-NC1-CORE".to_string(),
            feature_label: "Collagen IV Triple-Helix / NC1 Domain (COL4A1)".to_string(),
            feature_description:
                "Conserved Type IV Collagen Gly-X-Y / NC1 sulfilimine scaffold (1LI1 1.90 A)"
                    .to_string(),
            status_window_suffix: "Collagen IV NC1 / Gly-X-Y Window".to_string(),
        };
    }
    if has_tok("PIPT") || has_tok("PHO84") || has_tok("4J05") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "PESPR", "DRIGR", "DRLGR", "GRKPL", "YFFVA", "QFFGA", "AIGVN", "FAGIP", "GRK",
            ]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "PIPT-MFS-CORE".to_string(),
            feature_label: "MFS H+-Pi Symporter Core & PO4 Pocket (PDB 4J05)".to_string(),
            feature_description:
                "Conserved fungal PHO84/PiPT MFS proton-phosphate symport motif & Asn431 PO4 anchor (4J05 2.90 A)"
                    .to_string(),
            status_window_suffix: "MFS Phosphate-Symport Window".to_string(),
        };
    }
    if has_tok("ABO") || has_tok("1LZI") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "YYLGGF", "YYMGAF", "DVDF", "DVDM", "WHDES", "YYLG", "YYMG", "DVD", "WGG",
            ]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "ABO-DXD-CORE".to_string(),
            feature_label: "ABO GT-A DXD Mn2+ Motif & A/B Specificity Switch (PDB 1LZI)".to_string(),
            feature_description:
                "Conserved Asp211-Val212-Asp213 Mn2+ coordination & Leu266/Gly268 A/B donor switch (1LZI 1.32 A)"
                    .to_string(),
            status_window_suffix: "ABO DXD & A/B Switch Window".to_string(),
        };
    }
    if has_tok("RH1") || has_tok("OPSIN") || has_tok("1U19") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "NPIIY", "NPVIY", "NKPFR", "CWLPY", "DRYVV", "ERYVV", "AKTS", "FLLLI",
            ]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: false,
            feature_id: "RH1-TM7-RET".to_string(),
            feature_label: "7-TM Opsin Chromophore Pocket & NPxxY Motif (PDB 1U19)".to_string(),
            feature_description:
                "Conserved TM7 Lys296 protonated Schiff-base & NPxxY switch across squamate RH1 (1U19 2.20 A)"
                    .to_string(),
            status_window_suffix: "7-TM Opsin Chromophore Window".to_string(),
        };
    }
    if has_tok("7S9A") {
        return SuppS1Profile {
            motifs: motifs_vec(&["GISTG", "VLGDL", "FAMLAA", "PVFGL", "SLSV", "GYQVDG"]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "SLC26A5-7S9A-POCKET".to_string(),
            feature_label: "Dolphin Prestin TM3–TM10 Anion/Salicylate Pocket (PDB 7S9A)".to_string(),
            feature_description:
                "Conserved TM3–TM10 helical dipole & Ser398/Leu397/Met451 salicylate pocket (7S9A 3.80 A)"
                    .to_string(),
            status_window_suffix: "Prestin TM3–TM10 Anion Window".to_string(),
        };
    }
    if has_tok("SLC26A5") || has_tok("PRESTIN") || has_tok("7LGU") {
        return SuppS1Profile {
            motifs: motifs_vec(&["GISTG", "VLGDL", "FAMLAA", "PVFGL", "SLSV", "GYQVDG"]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "SLC26A5-TM10-CL".to_string(),
            feature_label: "Prestin TM3–TM10 Anion Pocket & Ser398 Motif (PDB 7LGU)".to_string(),
            feature_description:
                "Conserved TM3–TM10 helical dipole & Ser398 chloride-coordinating electromotive core (7LGU 2.30 A)"
                    .to_string(),
            status_window_suffix: "Prestin TM3–TM10 Anion Window".to_string(),
        };
    }
    if has_tok("OBP3") || has_tok("4Z39") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "CLMKCMI", "CMITKLG", "ACNASED", "FTTEQID", "KLGLLN", "CLMKC", "ACNAS",
            ]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "OBP3-CYS-FUNNEL".to_string(),
            feature_label: "OBP3 6-Cys Disulfide Core (PDB 4Z39)".to_string(),
            feature_description:
                "Conserved Cys17-44 / Cys40-101 / Cys86-110 disulfide fold & Thr7/Thr27 pocket (4Z39 1.30 A)"
                    .to_string(),
            status_window_suffix: "OBP3 6-Cys Disulfide & Pocket Window".to_string(),
        };
    }
    if has_tok("P2RX4") || has_tok("P2X4") || has_tok("4DW1") {
        return SuppS1Profile {
            motifs: motifs_vec(&["NFTILIK", "KGKIV", "TCEV", "NFRKY", "KYYEK", "RCRVL", "AFNFR"]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "P2X4-ATP-CLEFT".to_string(),
            feature_label: "P2X4 ATP-Binding Cleft (PDB 4DW1)".to_string(),
            feature_description:
                "Conserved orthosteric ATP-binding Arg298/Lys316/Asn296 & disulfide fold (4DW1 2.80 A)"
                    .to_string(),
            status_window_suffix: "P2X4 ATP-Cleft Window".to_string(),
        };
    }
    if has_tok("TLR1") || has_tok("2Z7X") {
        return SuppS1Profile {
            motifs: motifs_vec(&["FPQSL", "FQQSL", "FQSL", "LSHN", "LDLS", "LNLS", "VLDL", "LSL"]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "TLR1-LIPID-RIM".to_string(),
            feature_label: "TLR1 LRR Horseshoe & Pam3CSK4 Lipid Channel (PDB 2Z7X)".to_string(),
            feature_description:
                "Conserved LRR9–LRR12 solenoid & Phe312/Gln316/Ser317 lipopeptide channel (2Z7X 2.10 A)"
                    .to_string(),
            status_window_suffix: "TLR1 Lipid-Channel Window".to_string(),
        };
    }
    if has_tok("CASR") || has_tok("5K5S") {
        return SuppS1Profile {
            motifs: motifs_vec(&["GPVS", "IGPS", "VIGP", "AAST", "SSTS", "SDVG", "EYSD", "DFLL"]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "CASR-VFT-CLEFT".to_string(),
            feature_label: "CaSR VFT L-Trp Cleft & Ca2+ Binding Pocket (PDB 5K5S)".to_string(),
            feature_description:
                "Conserved Class C GPCR Venus-Flytrap Ser147/Ala168/Ser170 cleft & Ca2+ clamp (5K5S 2.60 A)"
                    .to_string(),
            status_window_suffix: "CaSR VFT Cleft Window".to_string(),
        };
    }
    if has_tok("OAS1") || has_tok("4IG8") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "DLDDP", "FLKGG", "GSKG", "PPAY", "KGGS", "DLDD", "DLD", "LKG", "PAY",
            ]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: true,
            feature_id: "OAS1-TRIAD-CORE".to_string(),
            feature_label: "OAS1 Catalytic Triad & Dual-Mg2+ Active Site (PDB 4IG8)".to_string(),
            feature_description:
                "Conserved Asp75/Asp77/Asp148 catalytic triad & Mg2+ A 401/402 donor pocket (4IG8 2.70 A)"
                    .to_string(),
            status_window_suffix: "OAS1 Catalytic Triad Window".to_string(),
        };
    }
    if has_tok("GPR139") || has_tok("7VUG") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "DRYIAV", "WWPNIW", "TLWAPR", "NTAINFF", "ADILV", "DRYIA", "WAPRII", "AINFFL",
            ]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: false,
            feature_id: "GPR139-7TM-POCKET".to_string(),
            feature_label: "Class A GPCR GPR139 7TM Orthosteric Pocket & DRYIAV Switch (PDB 7VUG)"
                .to_string(),
            feature_description:
                "Conserved TM3 DRYIAV, ECL2 Trp166/Trp170 lid, TM6 Arg244 & TM7 Asn271 pocket (7VUG 3.20 A)"
                    .to_string(),
            status_window_suffix: "GPR139 7TM Pocket Window".to_string(),
        };
    }
    if has_tok("CRT1") || has_tok("9YI4") || has_tok("8EIS") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "YTGWINM", "WINMWSF", "TYPFDEH", "CEIYLC", "CVALHTI", "IWTPPIK", "MCNSMD",
                "YAFAPMY",
            ]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: true,
            strip_his_motifs: false,
            feature_id: "CRT1-HYDROPHOBIC-POCKET".to_string(),
            feature_label: "Cephalopod CRT1 Cys-Loop & Hydrophobic Pocket (PDB 9YI4)".to_string(),
            feature_description:
                "Conserved C-X13-C Cys-loop, Loop-C vicinal CC loss & Trp122/Phe124/Ala152 steroid pocket (9YI4 2.80 A)"
                    .to_string(),
            status_window_suffix: "CRT1 Hydrophobic Pocket Window".to_string(),
        };
    }
    if (has_tok("RAN") && has_tok("GTPASE"))
        || has_tok("GSP1")
        || has_tok("1BYU")
        || (is_universal_ae && !has_pfx("CYP") && !has_tok("P450"))
    {
        return SuppS1Profile {
            motifs: motifs_vec(&["GDGGTGKT", "GDGGT", "DGGTG", "GTGKT", "DTAGQE", "NKVD", "FNVWD"]),
            strip_heme_motifs: true,
            strip_gxgxxg_motifs: false,
            strip_his_motifs: false,
            feature_id: "RAN-PLOOP".to_string(),
            feature_label: "Ran GTPase Walker A P-Loop (GDGGTGKT)".to_string(),
            feature_description:
                "Conserved Walker A phosphate/Mg2+-GDP/GTP switch gating nuclear import/export (1BYU 2.15 A)"
                    .to_string(),
            status_window_suffix: "P-Loop & Switch II Window".to_string(),
        };
    }
    if has_pfx("CYP") || has_tok("P450") || has_tok("1TQN") || has_tok("HEME") {
        return SuppS1Profile {
            motifs: motifs_vec(&[
                "PFGDGPRNCIG", "FGDGPRNCIG", "GPRLC", "GPRNC", "GPRMC", "FGDGP", "GKRNC",
                "GPRSC", "GPRIC", "GPRAC", "FGAGP", "FGEGP", "FSAGP", "FGGGP",
            ]),
            strip_heme_motifs: false,
            strip_gxgxxg_motifs: false,
            strip_his_motifs: false,
            feature_id: "CYP450-HEME".to_string(),
            feature_label: "Heme-Thiolate Cys-Loop (PFGDGPRNCIG)".to_string(),
            feature_description: "Proximal Cys axial thiolate coordinating catalytic Fe3+ (2.35 A)"
                .to_string(),
            status_window_suffix: "Heme-Thiolate Signature Window".to_string(),
        };
    }

    // Generic non-CYP450 declarative study fallback: never mislabel novel genes as CYP450-HEME
    let short_title = truncate_word_clean(theme.supp_s1_title.trim(), 52);
    let label = if short_title.is_empty() {
        "Conserved Focal Coding Domain Core".to_string()
    } else {
        format!("Conserved Core — {}", short_title)
    };
    SuppS1Profile {
        motifs: motifs_vec(&[]),
        strip_heme_motifs: true,
        strip_gxgxxg_motifs: true,
        strip_his_motifs: true,
        feature_id: "FOCAL-CORE".to_string(),
        feature_label: label,
        feature_description: "Codon-locked orthologous active-site core (0 internal stops)"
            .to_string(),
        status_window_suffix: "Conserved Coding Core Window".to_string(),
    }
}
