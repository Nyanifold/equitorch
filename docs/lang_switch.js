(function () {
  var rtdLangMap = {
    en: "en",
    zh: "zh-cn",
  };

  function isReadTheDocs() {
    if (document.querySelector('meta[name="readthedocs-addons-api-version"]')) {
      return true;
    }
    var host = window.location.hostname || "";
    if (/(^|\.)readthedocs\.(io|org)$/i.test(host)) {
      return true;
    }
    return /^\/(zh-cn|zh_cn|zh-hans)(\/|$)/i.test(window.location.pathname);
  }

  function updateRtdLangMapFromAddons(data) {
    if (!data || !data.projects) return;
    var entries = [];
    if (data.projects.current) entries.push(data.projects.current);
    if (Array.isArray(data.projects.translations)) {
      entries = entries.concat(data.projects.translations);
    }
    entries.forEach(function (proj) {
      var code = proj && proj.language && proj.language.code;
      if (!code) return;
      var lower = String(code).toLowerCase();
      if (lower === "en" || lower.indexOf("en-") === 0) {
        rtdLangMap.en = code;
      } else if (
        lower === "zh" ||
        lower === "zh-cn" ||
        lower === "zh_cn" ||
        lower === "zh-hans"
      ) {
        rtdLangMap.zh = code;
      }
    });
  }

  function buildTargetHref(lang) {
    var path = window.location.pathname;
    var hash = window.location.hash || "";

    if (isReadTheDocs()) {
      var targetCode = rtdLangMap[lang] || lang;
      // Read the Docs URL structure: /<lang>/<version>/<rest>
      var rtdMatch = path.match(/^\/([^/]+)\/([^/]+)(\/.*)?$/);
      if (rtdMatch) {
        var version = rtdMatch[2];
        var rest = rtdMatch[3] || "/";
        return "/" + targetCode + "/" + version + rest + hash;
      }
      return "/" + targetCode + "/latest/";
    }

    // Local bilingual preview structure (scripts/serve_docs.sh): /<lang>/<rest>
    var localMatch = path.match(/^\/(zh|en)(\/.*)?$/);
    if (localMatch) {
      var localRest = localMatch[2] || "/";
      return "/" + lang + localRest + hash;
    }
    return "/" + lang + "/";
  }

  function rewriteLinks() {
    var links = document.querySelectorAll(".md-select__link");
    links.forEach(function (el) {
      var lang = el.getAttribute("hreflang");
      if (lang !== "zh" && lang !== "en") return;
      el.setAttribute("href", buildTargetHref(lang));
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", rewriteLinks);
  } else {
    rewriteLinks();
  }

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(rewriteLinks);
  }

  document.addEventListener("readthedocs-addons-data-ready", function (event) {
    if (event && event.detail && typeof event.detail.data === "function") {
      updateRtdLangMapFromAddons(event.detail.data());
      rewriteLinks();
    }
  });
})();
