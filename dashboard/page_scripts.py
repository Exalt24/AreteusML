"""The small scripts the pages add for focus, scrolling and the Back button."""

from __future__ import annotations

import json

import streamlit as st
from options import in_process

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


# After an example is pressed on a short screen, Predict can be below the fold. The number makes each script new.
SHOW_PREDICT = """<script>/* example {run} */
{{
const show = (started) => {{
  const predict = [...document.querySelectorAll('[data-testid="stMain"] button')]
    .find((button) => button.innerText.trim().startsWith('Predict'));
  if (!predict) {{ if (Date.now() - started < 3000) setTimeout(show, 100, started); return; }}
  if (predict.getBoundingClientRect().bottom > window.innerHeight - 10) predict.scrollIntoView({{block: 'center'}});
}};
setTimeout(show, 300, Date.now());
}}
</script>"""


# Run after a row is ticked. A long list leaves its details under a phone's screen, and a swipe on the table
# scrolls only the table's rows.
SHOW_PICKED = """<script>/* picked {row} */
{{
const show = (started) => {{
  const details = document.querySelector('.st-key-picked_row');
  // "nearest" shows the whole block with its button, or its start when a long message is taller than the screen
  if (details && details.querySelector('button')) details.scrollIntoView({{ block: "nearest" }});
  else if (Date.now() - started < 2000) setTimeout(show, 100, started);
}};
setTimeout(show, 150, Date.now());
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


# The hosted demo's outer page adds a history entry each time it is told the address changed, and Streamlit
# tells it so on every Back, which left the next Back doing nothing. Only that message, sent while a Back is
# being handled, is held. A cross origin outer page refuses the change and is left alone.
HOLD_BACK = """
  if (window.parent !== window) {
    try {
      const tell = window.parent.postMessage.bind(window.parent);
      window.parent.postMessage = (message, ...rest) => {
        const goingBack = window.event?.type === 'popstate' && history.state?.areteusPage;
        if (goingBack && message?.type === 'SET_QUERY_PARAM') return;
        tell(message, ...rest);
      };
    } catch (refused) {}
  }
"""


# Added once per visit. A keyboard press on the menu button (detail 0) lands on the current page name,
# focus leaving a phone's menu closes it, however it was opened, and Back shows the page in the address.
MENU_FOCUS = """<script>
if (!window.areteusMenuFocus) {
  window.areteusMenuFocus = true;%HOLD_BACK%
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
  // The page the visit starts on, so Back can come back to it.
  const first = document.querySelector('[data-testid="stSidebar"] input[type="radio"]:checked');
  if (first) {
    history.replaceState({...history.state, areteusPage: first.closest('label').textContent.trim()}, '');
  }
  // Streamlit redraws nothing on Back, so the menu item the address names is picked again. The address is
  // already right then, and with several quick presses Streamlit writes pages from earlier ones late, so
  // nothing is added to history until the visitor does something. The pick made here is not the visitor.
  let returned = false;
  const push = history.pushState.bind(history);
  history.pushState = (state, title, url) => {
    if (!returned) return push(state, title, url);
  };
  for (const name of ['pointerdown', 'keydown', 'click']) {
    window.addEventListener(name, (event) => { if (event.isTrusted) returned = false; }, true);
  }
  window.addEventListener('popstate', () => {
    returned = true;
    const pages = [...document.querySelectorAll('[data-testid="stSidebar"] label:has(input[type="radio"])')];
    const want = history.state?.areteusPage || new URLSearchParams(location.search).get('page');
    const item = pages.find((page) => page.textContent.trim() === want) || pages[0];
    if (item && !item.querySelector('input').checked) item.click();
  });
}
</script>"""


MENU_FOCUS = MENU_FOCUS.replace("%HOLD_BACK%", HOLD_BACK)


# Added once per visit, beside the menu script. Streamlit drops focus to the page when a picture goes full screen or
# back, when a file is added or removed and when arrows change a tab that reruns the page, and its overlay menu
# ignores Escape.
KEEP_FOCUS = """<script>
if (!window.areteusKeepFocus) {
  window.areteusKeepFocus = true;
  const soon = (find, started) => {
    const target = find();
    if (target) target.focus();
    if (document.activeElement !== target && Date.now() - started < 2000) setTimeout(soon, 100, find, started);
  };
  const backTo = (uploader) => setTimeout(() => {
    if (document.activeElement === document.body) uploader.querySelector('button')?.focus();
  }, 900);
  let opener = null;
  let tabKeys = 0;  // the last arrow press on a tab, forgotten once the mouse or a finger is used
  document.addEventListener('pointerdown', () => { tabKeys = 0; }, true);
  document.addEventListener('keydown', (event) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    if (!event.target.closest?.('[role="tablist"]')) return;
    const press = tabKeys = Date.now();
    const hold = () => {
      if (tabKeys !== press) return;  // a later press or a click has taken over
      if (document.activeElement === document.body) document.querySelector('[role="tab"][aria-selected="true"]')?.focus();
      if (Date.now() - press < 2500) setTimeout(hold, 100);
    };
    setTimeout(hold, 100);
  }, true);
  const NAME = 'button[aria-label^="Fullscreen"]';  // a table or chart says "Fullscreen", a picture adds its name
  const CLOSE = 'button[aria-label^="Close fullscreen"]';
  document.addEventListener('click', (event) => {
    if (event.detail !== 0) return;  // a keyboard press
    const button = event.target.closest?.('button');
    if (!button) return;
    const uploader = button.closest('[data-testid="stFileUploader"]');
    if (uploader) return backTo(uploader);
    const label = (button.getAttribute('aria-label') || '').toLowerCase();
    if (label.startsWith('close fullscreen')) {
      setTimeout(soon, 300, () => opener?.querySelector(NAME), Date.now());
    } else if (label.startsWith('fullscreen')) {
      opener = button.closest('[data-testid="stElementContainer"]');
      setTimeout(soon, 300, () => document.querySelector(CLOSE), Date.now());
    }
  }, true);
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || !opener || !document.querySelector(CLOSE)) return;
    setTimeout(soon, 350, () => opener?.querySelector(NAME), Date.now());
  }, true);
  document.addEventListener('change', (event) => {
    const uploader = event.target.closest?.('[data-testid="stFileUploader"]');
    if (uploader) backTo(uploader);
  }, true);
  document.addEventListener('click', (event) => {
    // A tap on the page already open changes nothing, so nothing else would put the phone's menu away.
    if (window.innerWidth > 768 || event.target.tagName === 'INPUT') return;
    const choice = event.target.closest('[data-testid="stSidebar"] [data-testid="stRadio"] label');
    if (!choice?.querySelector('input:checked')) return;
    document.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
  }, true);
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || window.innerWidth > 768) return;
    const menu = document.querySelector('[data-testid="stSidebar"]');
    if (!menu || !menu.contains(document.activeElement)) return;
    menu.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
    setTimeout(soon, 350, () => document.querySelector('[data-testid="stExpandSidebarButton"]'), Date.now());
  });
}
</script>"""


# The one process demo never writes the page into the address (its host would add two entries a page), so each
# page gets one entry of our own, which the host does not see. After Back the script above swallows it.
OWN_ENTRY = """<script>/* turn {turn} */
if (history.state?.areteusPage !== {page}) history.pushState({{areteusPage: {page}}}, '');
</script>"""


def arrive_on_new_page() -> None:
    """Start the new page at its top, and on a phone put the menu away."""
    turn = st.session_state.get("page_turns", 0)
    if turn != st.session_state.get("turn_shown", 0):
        st.session_state["turn_shown"] = turn
        to_results = "true" if st.session_state.pop("to_results", False) else "false"
        st.html(ARRIVE.format(turn=turn, to_results=to_results), unsafe_allow_javascript=True)
        if in_process():
            page = json.dumps(st.session_state["page"])
            st.html(OWN_ENTRY.format(turn=turn, page=page), unsafe_allow_javascript=True)
