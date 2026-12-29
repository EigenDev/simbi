// =============================================================================
// collection.rs
//
// bind each admitted source's numbered parameters in a private range. stage
// reads keep their shared names. contributions to each conserved component
// add in declaration order and materialize once.
//
// usage:
//   let (programs, values) = AdmittedSources::compose_numbered(terms)?;
// =============================================================================

use super::{AdmittedSources, Read, SourceProgram};
use crate::simulation_laws::fold_additive;
use crate::source_spec::user_params::{NUMBERED_PREFIX, numbered};

impl AdmittedSources {
    /// combine sources admitted on the same regime and dimension. each term
    /// owns its local p0, p1, ... across all its targets. the returned parameter
    /// vector follows term order, even when a field reads only some parameters.
    pub fn compose_numbered<'a>(
        terms: impl IntoIterator<Item = (&'a Self, &'a [f64])>,
    ) -> Result<(Self, Vec<f64>), String> {
        let mut values = Vec::new();
        let mut contributions = Vec::new();
        for (term, local) in terms {
            for (target, program) in term {
                let bound = rebase(program, values.len(), local.len())?;
                contributions.push((target.clone(), bound));
            }
            values.extend_from_slice(local);
        }
        Ok((Self::sum_targets(contributions)?, values))
    }

    /// group admitted contributions by first mention of the target, retaining
    /// the order of the rates within each group.
    pub(crate) fn sum_targets(contributions: Vec<(String, SourceProgram)>) -> Result<Self, String> {
        let mut groups: Vec<(String, Vec<SourceProgram>)> = Vec::new();
        for (target, program) in contributions {
            if let Some((_, terms)) = groups.iter_mut().find(|(name, _)| name == &target) {
                let width = terms[0].outputs().len();
                if program.outputs().len() != width {
                    return Err(format!(
                        "source target '{target}' has incompatible component counts: {width} and {}",
                        program.outputs().len()
                    ));
                }
                terms.push(program);
            } else {
                groups.push((target, vec![program]));
            }
        }
        let pairs = groups.into_iter().map(|(target, mut terms)| {
            let program = if terms.len() == 1 {
                terms.pop().unwrap()
            } else {
                fold_additive(&target, &terms)
            };
            (target, program)
        });
        Ok(Self::new(pairs.collect()))
    }
}

fn rebase(program: &SourceProgram, first: usize, count: usize) -> Result<SourceProgram, String> {
    let names = program
        .params()
        .iter()
        .map(|name| {
            if Read::parse(name).is_some() {
                return Ok(name.clone());
            }
            let index = name
                .strip_prefix(NUMBERED_PREFIX)
                .and_then(|suffix| suffix.parse::<usize>().ok())
                .filter(|&ii| ii < count && numbered(0, ii) == *name)
                .ok_or_else(|| {
                    format!("source parameter '{name}' is outside its {count} numbered values")
                })?;
            Ok(numbered(first, index))
        })
        .collect::<Result<Vec<_>, String>>()?;
    if names == program.params() {
        return Ok(program.clone());
    }
    Ok(SourceProgram::trace(|cx| {
        let inputs = program
            .params()
            .iter()
            .cloned()
            .zip(names.iter().map(|name| cx.scalar(name)))
            .collect();
        cx.splice_source(program, &inputs)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SourceEvaluator;

    fn term(name: &str) -> AdmittedSources {
        let program = SourceProgram::trace(|cx| vec![cx.scalar("pre") * cx.scalar(name)]);
        AdmittedSources::new(vec![("nrg".into(), program)])
    }

    #[test]
    fn repeated_local_names_are_independent_and_fields_keep_one_input() {
        let one = term("p0");
        let two = term("p1");
        let inputs: [(_, &[f64]); 3] = [(&one, &[2.0]), (&two, &[13.0, 3.0]), (&one, &[7.0])];
        let (sum, values) = AdmittedSources::compose_numbered(inputs).unwrap();
        assert_eq!(values, [2.0, 13.0, 3.0, 7.0]);
        assert_eq!(sum.len(), 1);
        let eval = SourceEvaluator::from_built(&sum);
        assert_eq!(eval.params_for("nrg").unwrap(), ["pre", "p0", "p2", "p3"]);
        let result = eval.eval(
            "nrg",
            &[("pre", 4.0), ("p0", 2.0), ("p2", 3.0), ("p3", 7.0)],
        );
        assert_eq!(result.unwrap(), [48.0]);
    }

    #[test]
    fn a_missing_local_parameter_cannot_borrow_the_next_terms_value() {
        for name in ["p1", "p00", "p", "g_ext_0"] {
            let bad = term(name);
            let next = term("p0");
            let inputs: [(_, &[f64]); 2] = [(&bad, &[2.0]), (&next, &[3.0])];
            let reason = AdmittedSources::compose_numbered(inputs).unwrap_err();
            assert!(reason.contains(name), "{reason}");
        }
    }
}
