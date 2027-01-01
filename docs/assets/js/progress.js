// Remembers the ticked checklist items in this browser and shows the
// progress of each project on the home page. Nothing is sent anywhere.
(function () {
  const PREFIX = "ml0to100:";

  function load(key) {
    try { return JSON.parse(localStorage.getItem(PREFIX + key)); } catch { return null; }
  }
  function save(key, value) {
    try { localStorage.setItem(PREFIX + key, JSON.stringify(value)); } catch { /* storage is off */ }
  }

  const match = location.pathname.match(/projects\/[^/]+\//);
  const items = [...document.querySelectorAll(".task-list-item")];
  const boxes = items.map((item) => item.querySelector("input[type=checkbox]"));

  // Let a click on the words tick the box too, and give the box a name
  items.forEach((item, index) => {
    const words = document.createElement("span");
    words.id = `check-${index}`;
    words.className = "task-words";
    const control = item.querySelector(".task-list-control");
    while (control.nextSibling) words.appendChild(control.nextSibling);
    item.appendChild(words);
    boxes[index].setAttribute("aria-labelledby", words.id);
    words.addEventListener("click", (event) => {
      if (!event.target.closest("a") && !String(getSelection())) boxes[index].click();
    });
  });

  if (match && boxes.length) {
    const page = match[0];
    const saved = load(page);
    const ticked = new Set(saved ? saved.ticked : []);
    boxes.forEach((box, index) => {
      box.checked = ticked.has(index);
      box.addEventListener("change", () => {
        if (box.checked) ticked.add(index); else ticked.delete(index);
        save(page, { ticked: [...ticked], total: boxes.length });
      });
    });
  }

  function showProgress() {
    document.querySelectorAll(".progress[data-page]").forEach((place) => {
      const saved = load(place.dataset.page);
      const count = saved ? Math.min(saved.ticked.length, saved.total) : 0;
      const done = count > 0 && count === saved.total;
      place.textContent = !count ? "" : done ? "Done" : `${count} of ${saved.total} ticked`;
      const row = place.closest("li");
      row.classList.toggle("is-started", count > 0);
      row.classList.toggle("is-done", done);
      row.style.setProperty("--share", count ? `${(100 * count) / saved.total}%` : "0%");
    });
  }
  showProgress();
  // The browser's Back button can show an old copy of the page
  addEventListener("pageshow", showProgress);

  // Hints and solutions get their own colour
  document.querySelectorAll(".md-content details > summary").forEach((summary) => {
    const words = summary.textContent.trim();
    if (words.startsWith("Hint")) summary.parentElement.classList.add("is-hint");
    else if (/^(Solution|Answer)/.test(words)) summary.parentElement.classList.add("is-solution");
  });

  // Small gaps in the theme for screen reader and keyboard users
  document.querySelector(".md-search")?.setAttribute("aria-label", "Search");
  addEventListener("load", () => {
    document.querySelectorAll(".md-typeset__scrollwrap").forEach((wrap) => {
      if (wrap.scrollWidth > wrap.clientWidth) wrap.tabIndex = 0;
    });
  });
})();
