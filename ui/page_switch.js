// Smooth page switches between Chat, Evaluation and Knowledge base.
// Runs in a hidden component iframe; installs one listener on the app document.
(function () {
  var P = window.parent, D;
  try { D = P.document; } catch (e) { return; }
  // Streamlit can recreate this iframe; listeners from a removed iframe stop running,
  // so each copy replaces the previous one instead of installing once.
  var prev = P.__ragPageSwitch;
  if (prev) {
    D.removeEventListener("click", prev.onClick, true);
    if (prev.observer) prev.observer.disconnect();
  }

  var pages = { "st-key-nav_btn_chat": "chat", "st-key-nav_btn_eval": "evaluation", "st-key-nav_btn_knowledge": "knowledge" };
  var target = P.__ragSwitchTarget || null, timer = null;

  function currentPage() {
    var m = D.querySelector(".rag-page-marker");
    return m ? m.getAttribute("data-page") : null;
  }
  function done() {
    D.body.classList.remove("rag-switching");
    target = P.__ragSwitchTarget = null;
    clearTimeout(timer);
  }
  function arrived() {
    if (!target) return;
    var marker = D.querySelector('.rag-page-marker[data-page="' + target + '"]');
    if (marker && !marker.closest('[data-stale="true"]') && !D.querySelector('[data-testid="stMain"] [data-stale="true"]')) done();
  }

  function onClick(e) {
    var holder = e.target.closest('[class*="st-key-nav_btn_"]');
    if (!holder) return;
    var button = holder.querySelector("button");
    if (!button || button.disabled) return;
    var key = Array.prototype.find.call(holder.classList, function (c) { return pages[c]; });
    var next = key ? pages[key] : null;
    if (!next || next === currentPage()) return;
    target = P.__ragSwitchTarget = next;
    D.body.classList.add("rag-switching");
    var main = D.querySelector('[data-testid="stMain"]');
    if (main) main.scrollTop = 0;
    P.scrollTo(0, 0);
    clearTimeout(timer);
    timer = setTimeout(done, 10000);  // never leave the page hidden
  }

  D.addEventListener("click", onClick, true);
  var observer = new P.MutationObserver(function () { if (target) arrived(); });
  observer.observe(D.body, { subtree: true, childList: true, attributes: true, attributeFilter: ["data-stale"] });
  P.__ragPageSwitch = { onClick: onClick, observer: observer };
  // Picked up mid-switch (the previous copy's timer died with its iframe).
  if (D.body.classList.contains("rag-switching")) {
    if (!target) done(); else { timer = setTimeout(done, 6000); arrived(); }
  }
})();
