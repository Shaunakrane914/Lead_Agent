from lead_enrichment.discovery import (
    extract_internal_candidates,
    select_initial_targets,
    select_targeted_next_pages,
)


def test_targeted_selection_prioritizes_missing_categories() -> None:
    html = """
    <html><body>
      <a href="/about">About Us</a>
      <a href="/pricing">Pricing</a>
      <a href="/team">Leadership Team</a>
      <a href="/contact">Contact Sales</a>
      <a href="/blog/post-1">Blog Post</a>
      <a href="/assets/whitepaper.pdf">Whitepaper</a>
      <a href="https://external.com/about">External</a>
    </body></html>
    """
    candidates = extract_internal_candidates("https://acme.ai", html)
    urls = [c.url for c in candidates]
    assert all("external.com" not in u for u in urls)
    assert all(not u.endswith(".pdf") for u in urls)

    initial = select_initial_targets(candidates, max_links=2)
    assert len(initial) == 2

    next_for_leadership = select_targeted_next_pages(
        candidates,
        visited_urls=set(initial),
        missing_fields=["leadership"],
        max_links=2,
    )
    assert any("/team" in u for u in next_for_leadership)

    next_for_contact = select_targeted_next_pages(
        candidates,
        visited_urls=set(initial) | set(next_for_leadership),
        missing_fields=["contact_points"],
        max_links=2,
    )
    assert any("/contact" in u for u in next_for_contact)


def test_extract_internal_candidates_deduplicates_trailing_slash_and_fragments() -> None:
    html = """
    <html><body>
      <a href="/about#top">About</a>
      <a href="/about/?utm_source=nav">About Us</a>
      <a href="https://www.acme.ai/company">Company</a>
    </body></html>
    """
    candidates = extract_internal_candidates("https://acme.ai", html)
    about_urls = [c.url for c in candidates if "about" in c.url]
    assert len(about_urls) == 1
    assert any("company" in c.url for c in candidates)
