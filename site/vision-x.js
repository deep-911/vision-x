// All measured values are rendered at build time. Switch between exact records.
(() => {
  const all = (selector) => Array.from(document.querySelectorAll(selector));
  const one = (selector) => document.querySelector(selector);

  function updateThreshold() {
    const selected = one('input[name="threshold"]:checked').value;
    for (const panel of all(".panel")) {
      panel.hidden = panel.id !== "cut-" + selected;
      if (!panel.hidden) one("#readout").textContent = panel.dataset.summary;
    }
  }

  function inspectEpoch() {
    const selected = one('input[name="epoch"]:checked').value;
    const lines = ["Epoch " + selected];
    for (const values of all("[data-epoch]")) {
      values.hidden = values.dataset.epoch !== selected;
      if (!values.hidden) {
        lines.push(
          values.parentElement.querySelector("figcaption").textContent,
          ...Array.from(values.children, (node) => node.textContent),
        );
      }
    }
    for (const mark of all(".mark"))
      mark.classList.toggle("active", mark.dataset.at === selected);
    one("#epoch-summary").textContent = lines.join(". ");
  }

  const menu = one(".menu");
  function setMenu(open) {
    menu.setAttribute("aria-expanded", String(open));
    one("#links").classList.toggle("visible", open);
  }
  menu.addEventListener("click", () => {
    const opening = menu.getAttribute("aria-expanded") !== "true";
    setMenu(opening);
    if (opening) one("#links a").focus();
  });
  document.addEventListener("click", (event) => {
    if (!menu.contains(event.target)) setMenu(false);
  });
  document.addEventListener("keydown", (event) => {
    if (
      event.key === "Escape" &&
      menu.getAttribute("aria-expanded") === "true"
    ) {
      setMenu(false);
      menu.focus();
    }
  });
  one(".nav").addEventListener("focusout", (e) => {
    if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget))
      setMenu(false);
  });
  one("#choices").addEventListener("change", updateThreshold);
  one(".epochs").addEventListener("change", inspectEpoch);
  for (const marker of all("[data-at]")) {
    marker.addEventListener("click", () => {
      one('input[name="epoch"][value="' + marker.dataset.at + '"]').checked =
        true;
      inspectEpoch();
    });
  }
  window.addEventListener("pageshow", () => {
    updateThreshold();
    inspectEpoch();
  });
  window
    .matchMedia("(max-width: 780px)")
    .addEventListener("change", () => setMenu(false));
  updateThreshold();
  inspectEpoch();
})();
