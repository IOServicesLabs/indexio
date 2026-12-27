use scip::symbol;
use scip::types::{descriptor, Descriptor, Symbol};

use crate::model::{
    DescriptorSuffix, ScipDescriptor, ScipPackageRef, ScipSymbol,
};

/// Parse a SCIP `Occurrence.symbol` / `SymbolInformation.symbol` string into
/// structured scheme, package, and descriptor components.
pub fn parse_scip_symbol(raw: &str) -> Result<ScipSymbol, String> {
    if raw.is_empty() {
        return Err("symbol string is empty".to_string());
    }
    let parsed = symbol::parse_symbol(raw).map_err(|e| format!("{e:?}"))?;
    convert_parsed_symbol(parsed)
}

/// Format a structured `scip::types::Symbol` back into SCIP symbol string form.
pub fn format_scip_symbol(symbol: &Symbol) -> String {
    symbol::format_symbol(symbol.clone())
}

fn convert_parsed_symbol(s: Symbol) -> Result<ScipSymbol, String> {
    if s.scheme == "local" {
        let local_id = s
            .descriptors
            .iter()
            .find(|d| d.suffix.enum_value() == Ok(descriptor::Suffix::Local))
            .map(|d| d.name.clone())
            .ok_or_else(|| "local symbol has no Local descriptor".to_string())?;
        if local_id.is_empty() || !symbol::is_simple_identifier(&local_id) {
            return Err(format!("invalid local symbol id {local_id:?}"));
        }
        return Ok(ScipSymbol {
            scheme: "local".to_string(),
            package: None,
            descriptors: vec![ScipDescriptor {
                name: local_id.clone(),
                disambiguator: String::new(),
                suffix: DescriptorSuffix::Local,
            }],
            is_local: true,
            local_id: Some(local_id),
        });
    }

    if s.scheme.is_empty() {
        return Err("global symbol has an empty scheme".to_string());
    }
    if s.descriptors.is_empty() {
        return Err("global symbol has no descriptors".to_string());
    }

    let package = s.package.as_ref().and_then(|p| {
        if p.manager.is_empty() && p.name.is_empty() && p.version.is_empty() {
            None
        } else {
            Some(ScipPackageRef {
                manager: p.manager.clone(),
                name: p.name.clone(),
                version: p.version.clone(),
            })
        }
    });

    let mut descriptors = Vec::with_capacity(s.descriptors.len());
    for d in &s.descriptors {
        descriptors.push(convert_descriptor(d)?);
    }

    Ok(ScipSymbol {
        scheme: s.scheme,
        package,
        descriptors,
        is_local: false,
        local_id: None,
    })
}

fn convert_descriptor(d: &Descriptor) -> Result<ScipDescriptor, String> {
    let suffix = match d.suffix.enum_value() {
        Ok(descriptor::Suffix::Namespace) | Ok(descriptor::Suffix::Package) => {
            DescriptorSuffix::Namespace
        }
        Ok(descriptor::Suffix::Type) => DescriptorSuffix::Type,
        Ok(descriptor::Suffix::Term) => DescriptorSuffix::Term,
        Ok(descriptor::Suffix::Method) => DescriptorSuffix::Method,
        Ok(descriptor::Suffix::TypeParameter) => DescriptorSuffix::TypeParameter,
        Ok(descriptor::Suffix::Parameter) => DescriptorSuffix::Parameter,
        Ok(descriptor::Suffix::Meta) => DescriptorSuffix::Meta,
        Ok(descriptor::Suffix::Local) => DescriptorSuffix::Local,
        Ok(descriptor::Suffix::Macro) => DescriptorSuffix::Macro,
        Ok(descriptor::Suffix::UnspecifiedSuffix) => DescriptorSuffix::Unspecified,
        Err(v) => return Err(format!("unknown descriptor suffix value {v}")),
    };
    Ok(ScipDescriptor {
        name: d.name.clone(),
        disambiguator: d.disambiguator.clone(),
        suffix,
    })
}

/// Canonical key for a SCIP symbol within an index. Global symbols use their
/// exact SCIP string; local symbols are scoped to their document path so
/// `local 1` in two files never merges. `document_path` is ignored for global
/// symbols.
pub fn scip_symbol_key(raw_symbol: &str, parsed: &ScipSymbol, document_path: &str) -> String {
    if parsed.is_local {
        local_scip_symbol_key(parsed.local_id.as_deref().unwrap_or(""), document_path)
    } else {
        raw_symbol.to_string()
    }
}

pub fn local_scip_symbol_key(local_id: &str, document_path: &str) -> String {
    format!("local:{document_path}:{local_id}")
}

/// Fallback key for a symbol string that failed SCIP grammar parsing. Keeps
/// local-looking strings document-scoped for safety.
pub fn fallback_scip_symbol_key(raw_symbol: &str, document_path: &str) -> String {
    if raw_symbol.starts_with("local ") {
        format!("unparsed-local:{document_path}:{raw_symbol}")
    } else {
        format!("unparsed-scip:{raw_symbol}")
    }
}

/// Best-effort display name from structured SCIP descriptors.
pub fn descriptor_display_name(sym: &ScipSymbol) -> Option<String> {
    sym.descriptors
        .iter()
        .rev()
        .find(|d| d.suffix != DescriptorSuffix::Parameter)
        .or_else(|| sym.descriptors.last())
        .map(|d| d.name.clone())
        .filter(|n| !n.is_empty())
}

/// Qualified name derived from SCIP namespace/type/term/method descriptors.
/// Excludes parameter/local descriptors; includes non-empty method
/// disambiguators so overloads remain distinguishable.
pub fn descriptor_qualified_name(sym: &ScipSymbol) -> String {
    let mut parts = Vec::new();
    for d in &sym.descriptors {
        match d.suffix {
            DescriptorSuffix::Namespace
            | DescriptorSuffix::Type
            | DescriptorSuffix::Term
            | DescriptorSuffix::Method
            | DescriptorSuffix::Macro
            | DescriptorSuffix::Meta => {
                if d.suffix == DescriptorSuffix::Method && !d.disambiguator.is_empty() {
                    parts.push(format!("{}({})", d.name, d.disambiguator));
                } else {
                    parts.push(d.name.clone());
                }
            }
            _ => {}
        }
    }
    parts.join("::")
}

/// Key of the parent symbol implied by dropping the final non-parameter
/// descriptor (for non-local SCIP symbols).
pub fn scip_parent_key(
    sym: &ScipSymbol,
    raw_symbol: &str,
) -> Option<String> {
    if sym.is_local {
        return None;
    }
    let last_non_param = sym
        .descriptors
        .iter()
        .rposition(|d| d.suffix != DescriptorSuffix::Parameter)?;
    if last_non_param == 0 {
        return None;
    }
    // Reconstruct via scip crate types so escaping matches SCIP rules.
    let mut proto_descriptors = Vec::with_capacity(last_non_param);
    for d in sym.descriptors.iter().take(last_non_param) {
        proto_descriptors.push(Descriptor {
            name: d.name.clone(),
            disambiguator: d.disambiguator.clone(),
            suffix: match d.suffix {
                DescriptorSuffix::Namespace => descriptor::Suffix::Namespace.into(),
                DescriptorSuffix::Type => descriptor::Suffix::Type.into(),
                DescriptorSuffix::Term => descriptor::Suffix::Term.into(),
                DescriptorSuffix::Method => descriptor::Suffix::Method.into(),
                DescriptorSuffix::TypeParameter => descriptor::Suffix::TypeParameter.into(),
                DescriptorSuffix::Parameter => descriptor::Suffix::Parameter.into(),
                DescriptorSuffix::Meta => descriptor::Suffix::Meta.into(),
                DescriptorSuffix::Local => descriptor::Suffix::Local.into(),
                DescriptorSuffix::Macro => descriptor::Suffix::Macro.into(),
                DescriptorSuffix::Unspecified => descriptor::Suffix::UnspecifiedSuffix.into(),
            },
            special_fields: protobuf::SpecialFields::default(),
        });
    }
    let proto = Symbol {
        scheme: sym.scheme.clone(),
        package: sym
            .package
            .as_ref()
            .map(|p| {
                protobuf::MessageField::some(scip::types::Package {
                    manager: p.manager.clone(),
                    name: p.name.clone(),
                    version: p.version.clone(),
                    special_fields: protobuf::SpecialFields::default(),
                })
            })
            .unwrap_or_default(),
        descriptors: proto_descriptors,
        special_fields: protobuf::SpecialFields::default(),
    };
    let formatted = format_scip_symbol(&proto);
    if formatted.is_empty() || formatted == raw_symbol {
        None
    } else {
        Some(formatted)
    }
}
