"""OpenCompass summarizer configuration for CopyGen."""

COPYGEN_SUMMARY_GROUP = 'copygen'
COPYGEN_DOMAIN_ABBRS = [
    'copygen_contract',
    'copygen_literature',
    'copygen_code',
    'copygen_random_sequence',
]

copygen_summary_groups = [{
    'name': COPYGEN_SUMMARY_GROUP,
    'subsets': [[abbr, 'exact_match_rate']
                for abbr in COPYGEN_DOMAIN_ABBRS],
    'metric': 'naive_average',
}]

summarizer = dict(
    dataset_abbrs=[COPYGEN_SUMMARY_GROUP, *[[abbr, 'exact_match_rate']
                                           for abbr in COPYGEN_DOMAIN_ABBRS]],
    summary_groups=copygen_summary_groups,
)
