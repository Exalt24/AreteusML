"""The small scripts the pages add for focus, scrolling and the Back button."""

from __future__ import annotations

import streamlit as st

# Run after a successful Predict. The number makes each script new, so it runs again.
SHOW_ANSWER = """<script>/* run {run} */
{{
const show = (started) => {{
  const heading = [...document.querySelectorAll('h3')].find((h) => h.textContent.trim() === 'Prediction');
  if (!heading) {{ if (Date.now() - started < 3000) setTimeout(show, 100, started); return; }}
  if (heading.getBoundingClientRect().top < window.innerHeight * 0.6) return;  // the answer is already in view
  heading.tabIndex = -1;
  heading.focus({{preventScroll: true}});
  heading.scrollIntoView();
}};
setTimeout(show, 300, Date.now());
}}
</script>"""


# Run in the browser once per page change. The number makes each script new, so it runs again.
ARRIVE = """<script>/* turn {turn} */
// A block of its own: the page keeps every script, so a bare const would clash on the second run.
{{
const main = document.querySelector('[data-testid="stMain"]');
if (main) main.scrollTo(0, 0);
if (main && (document.activeElement === document.body || main.contains(document.activeElement))) {{
  main.focus({{preventScroll: true}});
}}
const close = document.querySelector('[data-testid="stSidebarCollapseButton"] button');
const menu = document.querySelector('[data-testid="stSidebar"]');
const byKeys = menu && menu.contains(document.activeElement) && document.activeElement.matches(':focus-visible');
// Up to this width the menu lies over the page. Arrow keys pick a page as they move, so a keyboard keeps it open.
if (close && window.innerWidth <= 768 && !byKeys) {{
  close.click();
  if (main) main.focus({{preventScroll: true}});  // the menu that held focus is now off screen
}}
if ({to_results}) {{
  const started = Date.now();
  const show = () => {{
    const heading = [...document.querySelectorAll('h3')].find((h) => h.textContent.trim() === 'Prediction');
    if (heading) {{
      // Focus goes with the view, so the next Tab carries on from the results and not from the top.
      heading.tabIndex = -1;
      heading.focus({{preventScroll: true}});
      heading.scrollIntoView();
    }}
    else if (Date.now() - started < 3000) setTimeout(show, 100);
  }};
  show();
}}
}}
</script>"""


# Added once per visit. A keyboard press on the menu button (detail 0) lands on the current page name,
# focus leaving a phone's menu closes it, however it was opened, and Back shows the page in the address.
MENU_FOCUS = """<script>
if (!window.areteusMenuFocus) {
  window.areteusMenuFocus = true;
  document.addEventListener('focusout', (event) => {
    const menu = event.target.closest?.('[data-testid="stSidebar"]');
    const next = event.relatedTarget;
    if (!menu || window.innerWidth > 768 || !next || menu.contains(next)) return;
    menu.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
  });
  document.addEventListener('click', (event) => {
    if (event.detail !== 0 || window.innerWidth > 768) return;
    if (!event.target.closest('[data-testid="stExpandSidebarButton"]')) return;
    const focus = (started) => {
      const current = document.querySelector('[data-testid="stSidebar"] input[type="radio"]:checked');
      if (current) current.focus();
      if (document.activeElement !== current && Date.now() - started < 2000) setTimeout(focus, 100, started);
    };
    setTimeout(focus, 350, Date.now());
  }, true);
  // Streamlit redraws nothing on Back, so the menu item the address names is picked again. A write of that
  // same page replaces the entry Back landed on instead of adding one, so Forward keeps working. Streamlit
  // often writes nothing then, so any write ends the wait: the next page picked adds its entry as usual.
  let returning = null;
  const push = history.pushState.bind(history);
  history.pushState = (state, title, url) => {
    const back = returning;
    returning = null;
    if (back && new URL(url, location.href).searchParams.get('page') === back) {
      return history.replaceState(state, title, url);
    }
    return push(state, title, url);
  };
  window.addEventListener('popstate', () => {
    const pages = [...document.querySelectorAll('[data-testid="stSidebar"] label:has(input[type="radio"])')];
    const want = new URLSearchParams(location.search).get('page');
    const item = pages.find((page) => page.textContent.trim() === want) || pages[0];
    if (!item || item.querySelector('input').checked) return;
    returning = item.textContent.trim();
    item.click();
  });
}
</script>"""


def arrive_on_new_page() -> None:
    """Start the new page at its top, and on a phone put the menu away."""
    turn = st.session_state.get("page_turns", 0)
    if turn != st.session_state.get("turn_shown", 0):
        st.session_state["turn_shown"] = turn
        to_results = "true" if st.session_state.pop("to_results", False) else "false"
        st.html(ARRIVE.format(turn=turn, to_results=to_results), unsafe_allow_javascript=True)
