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
  const boxes = [...document.querySelectorAll(".task-list-item input[type=checkbox]")];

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

  document.querySelectorAll(".progress[data-page]").forEach((place) => {
    const saved = load(place.dataset.page);
    if (!saved || !saved.ticked.length) return;
    const done = saved.ticked.length >= saved.total;
    place.textContent = done ? "Done" : `${saved.ticked.length} of ${saved.total}`;
    place.classList.toggle("is-done", done);
  });
})();
