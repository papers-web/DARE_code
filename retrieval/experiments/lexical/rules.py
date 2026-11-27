"""Terminology substitution rules for lexical-robustness evaluation."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Rule:
    name: str
    category: str
    pattern: str
    replacement: str


PROTECTED_RE = re.compile(
    r"\b(?:inverse|skew|wrapped|folded|truncated|generalized|extended|split|rectified|"
    r"neutrosophic|half|asymmetric|non|log)[-_ ](?:normal|gaussian)\b|"
    r"\blognormal\b|"
    r"\bpoisson[-_ ](?:lindley|lognormal|log[-_ ]normal)\b|"
    r"\b(?:compound|generalized|double|com)[-_ ]poisson\b|"
    r"\bgaussian[-_ ](?:process(?:es)?|kernels?|covariance|copulas?)\b|"
    r"\bnormal\s+(?:range|data\s*frame|outputs?|operations?|routines?|behaviou?r|"
    r"workflow|use|tissues?|samples?|cells?|controls?|subjects?|individuals?|groups?|"
    r"participants?|population|brains?|organs?)\b|"
    r"\b(?:gaussian|poisson|normal)\(",
    re.IGNORECASE,
)


RULES = (
    Rule("zero_inflated", "distribution", r"\bzero[-_ ]inflated\b", "excess-zero"),
    Rule("normally_distributed", "distribution", r"\bnormally[-_ ]distributed\b", "bell-shaped"),
    Rule(
        "normal_gaussian",
        "distribution",
        r"\bgaussian\b|\bnormal\b(?=\s+(?:distributions?|densit(?:y|ies)|noise|errors?|residuals?|random|variables?|assumptions?|priors?|models?|tests?)\b)|(?<=')normal(?=')|(?<=\")normal(?=\")",
        "bell-shaped",
    ),
    Rule("high_dimensionality", "structure", r"\bhigh[-_ ]dimensionality\b", "many variables"),
    Rule("low_dimensionality", "structure", r"\blow[-_ ]dimensionality\b", "few variables"),
    Rule("high_dimensional", "structure", r"\bhigh[-_ ]dimensional\b", "many-variable"),
    Rule("low_dimensional", "structure", r"\blow[-_ ]dimensional\b", "few-variable"),
    Rule("sparsity", "structure", r"\bsparsity\b", "zero-entry prevalence"),
    Rule("sparse", "structure", r"\bsparse\b", "mostly-zero"),
)


def paraphrase(query, categories=("distribution", "structure"), rules=RULES, protected_re=PROTECTED_RE):
    selected = [rule for rule in rules if rule.category in categories]
    pattern = re.compile(
        "|".join(f"(?P<r{i}>{rule.pattern})" for i, rule in enumerate(selected)),
        re.IGNORECASE,
    )
    changes = []
    protected = [(match.start(), match.end()) for match in protected_re.finditer(query)]

    def replace(match):
        if any(match.start() < end and match.end() > start for start, end in protected):
            return match.group()
        rule = selected[int(match.lastgroup[1:])]
        changes.append(
            {
                "rule": rule.name,
                "category": rule.category,
                "matched_text": match.group(),
                "replacement": rule.replacement,
                "start": match.start(),
                "end": match.end(),
            }
        )
        return rule.replacement

    return pattern.sub(replace, query), changes
