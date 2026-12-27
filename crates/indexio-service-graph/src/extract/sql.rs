use std::sync::LazyLock;

use regex::Regex;

use crate::model::{Language, ServiceFact, SqlDirection, SqlFact, SqlOperation};
use crate::normalize::normalize_table_name;
use crate::scan::{mask_comments, ExtractContext};

static SQL_CALL_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?is)(?:\b(?:query|query_as|query_scalar|query_for_list|execute|executemany|update|batch_update|execute_update|execute_query|fetch_one|fetch_all|fetchrow|fetchall|prepare|create_query|createQuery)\s*(?:::<[^>]*>)?\s*!?\s*\(\s*$|@Query\s*\(\s*(?:value\s*=\s*)?$|\b(?:sql|query|SQL|QUERY)\s*[:=]\s*(?:r#*)?$)"#,
    )
    .unwrap()
});

static SQL_LIKE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?is)\b(?:select\b[\s\S]*?\bfrom\b|insert\s+into\b|update\s+["`\[]?\w+|delete\s+from\b|create\s+(?:or\s+replace\s+)?table\b|alter\s+table\b|drop\s+table\b|truncate\s+(?:table\s+)?\w+)"#,
    )
    .unwrap()
});

pub(crate) fn looks_like_sql(text: &str) -> bool {
    SQL_LIKE.is_match(text)
}

pub(crate) fn extract_sql_file(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let ctx = ExtractContext::new(
        repo,
        path,
        content,
        mask_sql_comments(content),
        Language::Sql,
    );
    emit_sql_region(&ctx, &ctx.masked.clone(), 0, content.len(), "sql", 0.96)
}

pub(crate) fn extract_sql_literals(
    ctx: &ExtractContext<'_>,
    triple_strings: bool,
    out: &mut Vec<ServiceFact>,
) {
    for lit in crate::scan::find_literals(ctx.source, &ctx.masked, triple_strings) {
        if lit.value.len() > 200_000 || !looks_like_sql(&lit.value) {
            continue;
        }
        let context_start =
            crate::scan::floor_char_boundary(&ctx.masked, lit.start.saturating_sub(180));
        if !SQL_CALL_CONTEXT.is_match(&ctx.masked[context_start..lit.start]) {
            continue;
        }
        let raw_len = lit.content_end - lit.content_start;
        let exact_offsets = lit.value.len() == raw_len;
        emit_sql_region(
            ctx,
            &lit.value,
            lit.content_start,
            lit.content_end,
            "sql-literal",
            0.88,
        )
        .into_iter()
        .for_each(|mut fact| {
            if !exact_offsets {
                if let ServiceFact::Sql(sql) = &mut fact {
                    sql.meta.location.range = ctx
                        .meta(lit.start, lit.end, "sql-literal", 0.88)
                        .location
                        .range;
                    sql.meta.evidence = lit
                        .value
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .chars()
                        .take(220)
                        .collect();
                }
            }
            out.push(fact);
        });
    }
}

fn emit_sql_region(
    ctx: &ExtractContext<'_>,
    sql: &str,
    base_byte: usize,
    fallback_end: usize,
    framework: &str,
    confidence: f32,
) -> Vec<ServiceFact> {
    let cleaned = mask_sql_comments(sql);
    let mut facts = Vec::new();
    for (stmt_start, stmt_end) in statements(&cleaned) {
        let statement = &cleaned[stmt_start..stmt_end];
        if !looks_like_sql(statement) {
            continue;
        }
        let tables = parse_tables(statement);
        for (table_offset_start, table_offset_end, direction, operation, table) in tables {
            let abs_start = base_byte + stmt_start + table_offset_start;
            let abs_end = (base_byte + stmt_start + table_offset_end).min(ctx.source.len());
            if base_byte + stmt_start >= ctx.source.len() || abs_start >= abs_end {
                let _ = fallback_end;
                continue;
            }
            facts.push(ServiceFact::Sql(SqlFact {
                meta: ctx.meta(abs_start, abs_end, framework, confidence),
                direction,
                operation,
                table: normalize_table_name(&table),
            }));
        }
    }
    facts
}

static TABLE_PATTERNS: LazyLock<Vec<(Regex, SqlDirection, SqlOperation)>> = LazyLock::new(|| {
    let ident = r#"(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*)(?:\s*\.\s*(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*))*"#;
    [
        (
            format!(r"(?i)\bINSERT\s+(?:OR\s+\w+\s+)?INTO\s+({ident})"),
            SqlDirection::Writer,
            SqlOperation::Insert,
        ),
        (
            format!(r"(?i)\bUPDATE\s+(?:ONLY\s+)?({ident})\s+SET\b"),
            SqlDirection::Writer,
            SqlOperation::Update,
        ),
        (
            format!(r"(?i)\bDELETE\s+FROM\s+({ident})"),
            SqlDirection::Writer,
            SqlOperation::Delete,
        ),
        (
            format!(r"(?i)\bTRUNCATE\s+(?:TABLE\s+)?({ident})"),
            SqlDirection::Writer,
            SqlOperation::Truncate,
        ),
        (
            format!(
                r"(?i)\bCREATE\s+(?:OR\s+REPLACE\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({ident})"
            ),
            SqlDirection::Migration,
            SqlOperation::CreateTable,
        ),
        (
            format!(r"(?i)\bALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?({ident})"),
            SqlDirection::Migration,
            SqlOperation::AlterTable,
        ),
        (
            format!(r"(?i)\bDROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?({ident})"),
            SqlDirection::Migration,
            SqlOperation::DropTable,
        ),
        (
            format!(r"(?i)\bFROM\s+({ident})"),
            SqlDirection::Reader,
            SqlOperation::Select,
        ),
        (
            format!(r"(?i)\bJOIN\s+({ident})"),
            SqlDirection::Reader,
            SqlOperation::Select,
        ),
    ]
    .into_iter()
    .map(|(pattern, direction, op)| (Regex::new(&pattern).unwrap(), direction, op))
    .collect()
});

fn parse_tables(statement: &str) -> Vec<(usize, usize, SqlDirection, SqlOperation, String)> {
    let mut out: Vec<(usize, usize, SqlDirection, SqlOperation, String)> = Vec::new();
    for (re, direction, operation) in TABLE_PATTERNS.iter() {
        for cap in re.captures_iter(statement) {
            let m = cap.get(1).unwrap();
            if *direction == SqlDirection::Reader {
                if let Some(word) = statement[m.start()..m.end()].split_whitespace().next() {
                    if matches!(word.to_ascii_uppercase().as_str(), "SELECT" | "LATERAL") {
                        continue;
                    }
                }
            }
            out.push((
                m.start(),
                m.end(),
                *direction,
                *operation,
                m.as_str().to_string(),
            ));
        }
    }

    let ctes = cte_names(statement);
    out.retain(|(_, _, dir, _, table)| {
        if *dir != SqlDirection::Reader {
            return true;
        }
        let bare = normalize_table_name(table);
        let last = bare.rsplit('.').next().unwrap_or(&bare);
        !ctes.iter().any(|cte| cte == last)
    });
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.4.cmp(&b.4)));
    out.dedup_by(|a, b| a.2 == b.2 && a.4.eq_ignore_ascii_case(&b.4) && a.0 == b.0);
    out
}

fn cte_names(statement: &str) -> Vec<String> {
    if !statement
        .trim_start()
        .to_ascii_uppercase()
        .starts_with("WITH ")
    {
        return Vec::new();
    }
    let re = Regex::new(r"(?i)(?:\bWITH|,)\s*([A-Za-z_][\w$]*)\s+AS\s*\(").unwrap();
    re.captures_iter(statement)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_ascii_lowercase()))
        .collect()
}

fn statements(masked: &str) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    let mut start = 0;
    for (idx, ch) in masked.char_indices() {
        if ch == ';' {
            if !masked[start..idx].trim().is_empty() {
                result.push((start, idx));
            }
            start = idx + 1;
        }
    }
    if !masked[start..].trim().is_empty() {
        result.push((start, masked.len()));
    }
    result
}

fn mask_sql_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = bytes.to_vec();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' || bytes[i] == b'"' || bytes[i] == b'`' {
            let q = bytes[i];
            i += 1;
            while i < bytes.len() {
                if bytes[i] == q {
                    if i + 1 < bytes.len() && bytes[i + 1] == q {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            while i < bytes.len() && bytes[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    out[i] = b' ';
                    out[i + 1] = b' ';
                    i += 2;
                    break;
                }
                if bytes[i] != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| mask_comments(source, false, false))
}
