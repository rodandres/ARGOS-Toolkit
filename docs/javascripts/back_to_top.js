(function () {
  function initBackToTop() {
    let btn = document.getElementById("argos-back-to-top");
    if (!btn) {
      btn = document.createElement("button");
      btn.id = "argos-back-to-top";
      btn.className = "argos-back-to-top";
      btn.type = "button";
      btn.setAttribute("aria-label", "Back to top");
      btn.innerHTML = '<span class="argos-back-to-top__arrow">↑</span> Top';
      btn.addEventListener("click", function () {
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      document.body.appendChild(btn);
    }

    function onScroll() {
      if (window.scrollY > 300) {
        btn.classList.add("argos-back-to-top--visible");
      } else {
        btn.classList.remove("argos-back-to-top--visible");
      }
    }

    window.removeEventListener("scroll", window.__argosScrollHandler);
    window.__argosScrollHandler = onScroll;
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(initBackToTop);
  } else {
    document.addEventListener("DOMContentLoaded", initBackToTop);
  }
})();
