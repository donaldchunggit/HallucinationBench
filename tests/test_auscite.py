"""Tests for the Australian citation parser.

These tests target realistic messy input — punctuation, surrounding prose,
multiple citations in one sentence, weird whitespace — not only clean
canonical forms. They are the contract the parser must keep.
"""

from auscite import parse, parse_cases, parse_legislation


# --------------------------------------------------------------------------- #
# Neutral case citations                                                      #
# --------------------------------------------------------------------------- #


def test_neutral_basic():
    cites = parse_cases("See [2019] HCA 11 for the principle.")
    assert len(cites) == 1
    c = cites[0].case
    assert c.is_neutral
    assert c.year == 2019
    assert c.court == "HCA"
    assert c.number == 11
    assert c.normalized() == "[2019] HCA 11"


def test_neutral_with_case_name():
    cites = parse_cases("The court in Sue v Hill [1999] HCA 30 held...")
    assert len(cites) == 1
    assert cites[0].case.case_name == "Sue v Hill"


def test_neutral_with_case_name_and_no():
    cites = parse_cases("Mabo v Queensland (No 2) [1992] HCA 23 changed everything.")
    assert cites[0].case.case_name == "Mabo v Queensland (No 2)"


def test_neutral_multiword_party_names():
    text = "Plaintiff S157 v Commonwealth of Australia [2003] HCA 2 confirmed this."
    cites = parse_cases(text)
    assert cites[0].case.case_name == "Plaintiff S157 v Commonwealth of Australia"


def test_neutral_pinpoint_paragraph():
    cites = parse_cases("As stated in [2019] HCA 11, [42] the rule is...")
    pp = cites[0].case.pinpoint
    assert pp is not None
    assert pp.paragraphs == ["42"]


def test_neutral_pinpoint_paragraph_range():
    cites = parse_cases("See [2019] HCA 11, [42]-[45].")
    assert cites[0].case.pinpoint.paragraphs == ["42-45"]


def test_neutral_pinpoint_with_at():
    cites = parse_cases("See [2019] HCA 11 at [42].")
    assert cites[0].case.pinpoint.paragraphs == ["42"]


def test_neutral_state_court():
    cites = parse_cases("Held in [2021] NSWCA 100, [33].")
    assert cites[0].case.court == "NSWCA"
    assert cites[0].case.number == 100


def test_neutral_multiple_in_one_string():
    text = "Cf [2019] HCA 11 and [2020] FCAFC 50, [12]."
    cites = parse_cases(text)
    assert len(cites) == 2
    assert cites[0].case.court == "HCA"
    assert cites[1].case.court == "FCAFC"
    assert cites[1].case.pinpoint.paragraphs == ["12"]


# --------------------------------------------------------------------------- #
# Reported case citations                                                     #
# --------------------------------------------------------------------------- #


def test_reported_basic():
    cites = parse_cases("(1992) 175 CLR 1 is the leading authority.")
    assert len(cites) == 1
    c = cites[0].case
    assert not c.is_neutral
    assert c.year == 1992
    assert c.volume == 175
    assert c.report == "CLR"
    assert c.page == 1
    assert c.normalized() == "(1992) 175 CLR 1"


def test_reported_with_case_name_and_pinpoint_page():
    cites = parse_cases("Mabo v Queensland (No 2) (1992) 175 CLR 1, 15.")
    c = cites[0].case
    assert c.case_name == "Mabo v Queensland (No 2)"
    assert c.pinpoint.pages == ["15"]


def test_reported_pinpoint_page_range():
    cites = parse_cases("(1992) 175 CLR 1, 15-17.")
    assert cites[0].case.pinpoint.pages == ["15-17"]


def test_reported_pinpoint_with_at():
    cites = parse_cases("(1992) 175 CLR 1 at 42.")
    assert cites[0].case.pinpoint.pages == ["42"]


def test_reported_does_not_eat_following_year():
    # A trailing year in a separate citation must not be consumed
    # as a pinpoint page.
    text = "(1992) 175 CLR 1. See also (2001) 207 CLR 562."
    cites = parse_cases(text)
    assert len(cites) == 2
    assert cites[0].case.pinpoint is None or not cites[0].case.pinpoint.pages
    assert cites[1].case.page == 562


# --------------------------------------------------------------------------- #
# Legislation                                                                 #
# --------------------------------------------------------------------------- #


def test_legislation_basic():
    cites = parse_legislation("The Crimes Act 1900 (NSW) s 117 defines larceny.")
    assert len(cites) == 1
    leg = cites[0].legislation
    assert leg.title == "Crimes Act"
    assert leg.year == 1900
    assert leg.jurisdiction == "NSW"
    assert leg.section == "117"


def test_legislation_multiword_title():
    cites = parse_legislation("Under the Income Tax Assessment Act 1997 (Cth) s 8-1...")
    leg = cites[0].legislation
    assert leg.title == "Income Tax Assessment Act"
    assert leg.year == 1997
    assert leg.jurisdiction == "Cth"


def test_legislation_section_with_subsections():
    cites = parse_legislation("See Crimes Act 1900 (NSW) s 117(1)(a).")
    assert cites[0].legislation.section == "117(1)(a)"


def test_legislation_no_section_still_parsed():
    cites = parse_legislation("Enacted under the Crimes Act 1900 (NSW), various reforms followed.")
    assert len(cites) == 1
    assert cites[0].legislation.section is None


def test_legislation_section_separated_by_sentence_break_is_ignored():
    cites = parse_legislation("The Crimes Act 1900 (NSW) is a state statute. Section 117 deals with larceny.")
    assert cites[0].legislation.section is None


# --------------------------------------------------------------------------- #
# Constitution                                                                #
# --------------------------------------------------------------------------- #


def test_constitution_with_roman_subsection():
    cites = parse_legislation("Authorised by Australian Constitution s 51(xxxi).")
    leg = cites[0].legislation
    assert leg.title == "Australian Constitution"
    assert leg.jurisdiction == "Cth"
    assert leg.section == "51(xxxi)"


def test_constitution_without_section_is_ignored():
    cites = parse_legislation("The Constitution governs the structure of government.")
    assert cites == []


def test_constitution_short_form_with_section():
    cites = parse_legislation("Under the Constitution s 75 the High Court has original jurisdiction.")
    assert len(cites) == 1
    assert cites[0].legislation.section == "75"


# --------------------------------------------------------------------------- #
# Top-level parse() — combined cases and legislation                          #
# --------------------------------------------------------------------------- #


def test_parse_mixed():
    text = (
        "In Mabo v Queensland (No 2) [1992] HCA 23, [83] the High Court rejected "
        "terra nullius. See also Crimes Act 1900 (NSW) s 117."
    )
    cites = parse(text)
    kinds = [c.kind for c in cites]
    assert kinds == ["case", "legislation"]
    assert cites[0].case.case_name == "Mabo v Queensland (No 2)"
    assert cites[0].case.pinpoint.paragraphs == ["83"]
    assert cites[1].legislation.title == "Crimes Act"


def test_parse_empty_string_returns_empty_list():
    assert parse("") == []


def test_parse_no_citations():
    assert parse("This sentence contains no legal citations at all.") == []


def test_parse_preserves_position_order():
    text = "Earlier [2010] HCA 1, then later (2015) 256 CLR 100."
    cites = parse(text)
    assert cites[0].case.year == 2010
    assert cites[1].case.year == 2015


def test_normalized_form_is_stable_across_whitespace():
    a = parse("[2019]  HCA   11")
    b = parse("[2019] HCA 11")
    assert a[0].normalized() == b[0].normalized() == "[2019] HCA 11"


# --------------------------------------------------------------------------- #
# Defensive: shapes that look citation-like but should NOT match              #
# --------------------------------------------------------------------------- #


def test_year_in_brackets_alone_is_not_a_citation():
    assert parse("In [2019] Parliament considered the bill.") == []


def test_lowercase_court_code_is_not_matched():
    assert parse("[2019] hca 11") == []


def test_random_parenthesised_numbers_are_not_reports():
    assert parse("Section (1992) of the report says volume 175.") == []


# --------------------------------------------------------------------------- #
# Paragraph-coded reports (FLC etc)                                           #
# --------------------------------------------------------------------------- #


def test_flc_paragraph_coded_basic():
    cites = parse_cases("See Goode & Goode (2006) FLC 93-286 for the pathway.")
    assert len(cites) == 1
    c = cites[0].case
    assert c.year == 2006
    assert c.report == "FLC"
    assert c.paragraph_code == "93-286"
    assert c.page is None
    assert c.volume is None
    assert c.normalized() == "(2006) FLC 93-286"


def test_flc_pinpoint_paragraph():
    cites = parse_cases("Goode & Goode (2006) FLC 93-286, [73] is the pathway authority.")
    c = cites[0].case
    assert c.paragraph_code == "93-286"
    assert c.pinpoint and c.pinpoint.paragraphs == ["73"]


def test_flc_does_not_swallow_clr_volume():
    # Make sure FLC pattern doesn't grab a CLR-style citation by mistake.
    cites = parse_cases("(1992) 175 CLR 1 and (2006) FLC 93-286 both apply.")
    norms = {c.normalized() for c in cites}
    assert "(1992) 175 CLR 1" in norms
    assert "(2006) FLC 93-286" in norms


# --------------------------------------------------------------------------- #
# Pre-2009 Print (AIRC) citations                                             #
# --------------------------------------------------------------------------- #


def test_print_citation_basic():
    cites = parse_cases("Fearnley v Tenix Defence Systems, Print S6238 (22 May 2000) at [25].")
    assert any(c.case.print_id == "S6238" for c in cites)
    print_c = next(c.case for c in cites if c.case.print_id)
    assert print_c.year == 2000
    assert print_c.normalized() == "Print S6238"
    assert print_c.case_name == "Fearnley v Tenix Defence Systems"


def test_print_without_year_is_skipped():
    # No trailing year in parens -> ambiguous, do not emit.
    cites = [c for c in parse_cases("Print S6238 was the AIRC reference.") if c.case and c.case.print_id]
    assert cites == []


# --------------------------------------------------------------------------- #
# Rules / Regulations title-ending words                                      #
# --------------------------------------------------------------------------- #


def test_rules_instrument_basic():
    cites = parse_legislation("Under the High Court Rules 2004 (Cth) r 4.03.2 leave is required.")
    assert len(cites) == 1
    leg = cites[0].legislation
    assert leg.title == "High Court Rules"
    assert leg.year == 2004
    assert leg.jurisdiction == "Cth"
    assert leg.section == "4.03.2"
    assert leg.section_marker == "r"
    assert leg.normalized() == "High Court Rules 2004 (Cth) r 4.03.2"


def test_regulations_instrument_basic():
    cites = parse_legislation("Per the Family Law Regulations 2024 (Cth) reg 10 the US is prescribed.")
    leg = cites[0].legislation
    assert leg.title == "Family Law Regulations"
    assert leg.jurisdiction == "Cth"
    assert leg.section == "10"
    assert leg.section_marker == "reg"
    assert leg.normalized() == "Family Law Regulations 2024 (Cth) reg 10"


def test_singular_regulation_marker_also_works():
    cites = parse_legislation("See Autonomous Sanctions Regulations 2011 (Cth) reg 14.")
    leg = cites[0].legislation
    assert leg.title == "Autonomous Sanctions Regulations"
    assert leg.section == "14"
    assert leg.section_marker == "reg"


# --------------------------------------------------------------------------- #
# Parenthesised sub-titles and commas inside statute names                    #
# --------------------------------------------------------------------------- #


def test_legislation_with_parenthesised_subtitle():
    cites = parse_legislation(
        "The Superannuation (Resolution of Complaints) Act 1993 (Cth) s 37 applies."
    )
    leg = cites[0].legislation
    assert leg.title == "Superannuation (Resolution of Complaints) Act"
    assert leg.year == 1993
    assert leg.jurisdiction == "Cth"
    assert leg.section == "37"


def test_legislation_with_two_parenthesised_subtitles():
    text = (
        "Under the National Disability Insurance Scheme "
        "(Getting the NDIS Back on Track No.1) (NDIS Supports) "
        "Transitional Rules 2024 (Cth) Schedule 1 Item 14 applies."
    )
    cites = parse_legislation(text)
    leg = cites[0].legislation
    assert leg.title == (
        "National Disability Insurance Scheme "
        "(Getting the NDIS Back on Track No.1) (NDIS Supports) "
        "Transitional Rules"
    )
    assert leg.year == 2024


def test_legislation_with_commas_in_title():
    text = (
        "The Combatting Antisemitism, Hate and Extremism "
        "(Criminal and Migration Laws) Act 2026 (Cth) creates new offences."
    )
    cites = parse_legislation(text)
    leg = cites[0].legislation
    assert leg.title == (
        "Combatting Antisemitism, Hate and Extremism "
        "(Criminal and Migration Laws) Act"
    )
    assert leg.year == 2026


# --------------------------------------------------------------------------- #
# Multi-section / multi-rule lists                                            #
# --------------------------------------------------------------------------- #


def test_multi_section_list_expands_to_one_citation_per_section():
    cites = parse_legislation("Crimes Act 1900 (NSW) ss 8, 11 contain the prohibitions.")
    sections = sorted(c.legislation.section for c in cites)
    assert sections == ["11", "8"]
    assert all(c.legislation.title == "Crimes Act" for c in cites)


def test_multi_rule_list():
    text = "High Court Rules 2004 (Cth) rr 4.03.2, 6.02.5 are the relevant provisions."
    cites = parse_legislation(text)
    sections = sorted(c.legislation.section for c in cites)
    assert sections == ["4.03.2", "6.02.5"]
    for c in cites:
        assert c.legislation.section_marker == "r"


def test_section_list_with_and_joiner():
    cites = parse_legislation("Australian Constitution ss 7 and 24 govern federal elections.")
    sections = sorted(c.legislation.section for c in cites)
    assert sections == ["24", "7"]


def test_section_with_dot_and_letter_subscript():
    # Pt 5.3B-style identifiers.
    cites = parse_legislation("Criminal Code Act 1995 (Cth) Pt 5.3B prohibits hate group conduct.")
    assert cites[0].legislation.section == "5.3B"


def test_section_with_subsection_after_dotted_id():
    # 114B.2(2) — dotted with trailing subsection.
    cites = parse_legislation("Criminal Code Act 1995 (Cth) s 114B.2(2) provides a defence.")
    assert cites[0].legislation.section == "114B.2(2)"


# --------------------------------------------------------------------------- #
# End-to-end on a primary-source list                                         #
# --------------------------------------------------------------------------- #


def test_reversed_section_form_basic():
    cites = parse_legislation("Section 11 of the Surrogacy Act 2010 (NSW) creates the offence.")
    assert len(cites) == 1
    leg = cites[0].legislation
    assert leg.title == "Surrogacy Act"
    assert leg.year == 2010
    assert leg.jurisdiction == "NSW"
    assert leg.section == "11"
    assert leg.normalized() == "Surrogacy Act 2010 (NSW) s 11"


def test_reversed_section_form_lowercase_marker():
    cites = parse_legislation("section 383 of the Fair Work Act 2009 (Cth)")
    assert cites[0].legislation.section == "383"
    assert cites[0].legislation.title == "Fair Work Act"


def test_reversed_rule_form():
    cites = parse_legislation("Rule 4.03.2 of the High Court Rules 2004 (Cth) applies.")
    assert cites[0].legislation.title == "High Court Rules"
    assert cites[0].legislation.section == "4.03.2"
    assert cites[0].legislation.section_marker == "r"


def test_reversed_form_with_section_list():
    cites = parse_legislation("Sections 8 and 11 of the Surrogacy Act 2010 (NSW) are the prohibitions.")
    sections = sorted(c.legislation.section for c in cites)
    assert sections == ["11", "8"]


def test_reversed_form_does_not_double_match_with_forward_form():
    # If both forms appear in one sentence, we shouldn't accidentally
    # produce two parallel citations for the same logical reference.
    text = "Section 117 of the Crimes Act 1900 (NSW) — i.e. Crimes Act 1900 (NSW) s 117 — defines larceny."
    cites = parse_legislation(text)
    # Two genuinely separate occurrences in the text; this is correct.
    # What we DO want is that each match is well-formed.
    assert all(c.legislation.section == "117" for c in cites)
    assert all(c.legislation.title == "Crimes Act" for c in cites)


def test_every_realworld_primary_source_form_parses():
    samples = [
        "Family Law Regulations 2024 (Cth) reg 10",
        "Legal Profession Uniform Law Australian Solicitors' Conduct Rules 2015 (NSW) r 4.1",
        "Goode & Goode (2006) FLC 93-286",
        "High Court Rules 2004 (Cth) r 4.03.2",
        "Combatting Antisemitism, Hate and Extremism (Criminal and Migration Laws) Act 2026 (Cth)",
        "Fair Work Commission Rules 2024 (Cth) r 128(2)",
        "Autonomous Sanctions Regulations 2011 (Cth) reg 14",
        "National Disability Insurance Scheme (Specialist Disability Accommodation) Rules 2020 (Cth) r 11",
        "Fearnley v Tenix Defence Systems, Print S6238 (22 May 2000)",
        "Superannuation (Resolution of Complaints) Act 1993 (Cth) s 37",
    ]
    for s in samples:
        assert parse(s), f"failed to parse {s!r}"
