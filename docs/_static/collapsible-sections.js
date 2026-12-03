document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".collapsible-section").forEach((marker) => {
    const heading = marker.closest("h1, h2, h3, h4, h5, h6");
    const section = heading?.closest("section");
    if (!section) return;

    const children = [...section.childNodes];
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    details.className = "tutorial-collapse";

    summary.append(heading);
    details.append(summary);

    for (const child of children) {
      if (child !== heading) details.append(child);
    }
    section.append(details);
  });

  // Expand hidden content when following a link into it.
  function revealTarget() {
    const id = decodeURIComponent(window.location.hash.slice(1));
    const target = document.getElementById(id);
    if (!target) return;

    // Sphinx also assigns anchors to the enclosing section itself.
    const ownDetails = target.querySelector(
      ":scope > details.tutorial-collapse"
    );
    if (ownDetails) ownDetails.open = true;

    for (let node = target; node; node = node.parentElement) {
      if (node.matches("details.tutorial-collapse")) node.open = true;
    }
    target.scrollIntoView();
  }

  window.addEventListener("hashchange", revealTarget);

  // Also handle clicking the same anchor after manually closing it.
  document.addEventListener("click", (event) => {
    if (event.target.closest('a[href^="#"]')) {
      setTimeout(revealTarget, 0);
    }
  });

  revealTarget();
});