(() => {
  "use strict";

  const shell = document.getElementById("appShell");
  const pageLinks = document.querySelectorAll("[data-page-link]");
  const pages = document.querySelectorAll("[data-page]");
  const breadcrumb = document.getElementById("breadcrumbCurrent");
  const searchInput = document.getElementById("tableSearch");
  const backdrop = document.getElementById("modalBackdrop");
  const modalTitle = document.getElementById("modalTitle");
  const modalDescription = document.getElementById("modalDescription");
  const modalSummary = document.getElementById("modalSummary");
  const modalConfirm = document.getElementById("modalConfirm");
  const toastRegion = document.getElementById("toastRegion");
  let modalAction = null;

  const pageTitles = {
    overview: "Overview",
    campaign: "New Campaign",
    monitoring: "Live Monitoring",
    bandit: "AI Bandit",
    vulnerabilities: "Vulnerabilities",
    analytics: "Analytics",
    history: "Campaign History",
    settings: "Settings",
  };

  function showPage(pageName) {
    if (!pageTitles[pageName]) return;

    pages.forEach((page) => {
      const selected = page.dataset.page === pageName;
      page.classList.toggle("is-visible", selected);
      page.hidden = !selected;
    });
    pageLinks.forEach((link) => {
      const selected = link.dataset.pageLink === pageName;
      link.classList.toggle("is-active", selected);
      if (link.matches("button.nav-item")) {
        if (selected) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
      }
    });

    breadcrumb.textContent = pageTitles[pageName];
    document.title = `${pageTitles[pageName]} · NetFuzz AI`;
    searchInput.value = "";
    filterRows("");
    shell.classList.remove("mobile-nav-open");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function filterRows(query) {
    const activePage = document.querySelector(".page.is-visible");
    if (!activePage) return;
    const normalized = query.trim().toLocaleLowerCase();
    activePage.querySelectorAll("tbody tr[data-row]").forEach((row) => {
      const severityFilter = row.dataset.severityVisible !== "false";
      const historyFilter = row.dataset.historyVisible !== "false";
      const matchesQuery = !normalized || row.textContent.toLocaleLowerCase().includes(normalized);
      row.hidden = !(severityFilter && historyFilter && matchesQuery);
    });
    updateVisibleCounts(activePage);
  }

  function updateVisibleCounts(page) {
    const findingCount = page.querySelector("#findingVisibleCount");
    if (findingCount) {
      findingCount.textContent = String(page.querySelectorAll('tbody tr[data-row]:not([hidden])').length);
    }
    const historyCount = page.querySelector("#historyVisibleCount");
    if (historyCount) {
      const visible = page.querySelectorAll('tbody tr[data-row]:not([hidden])').length;
      historyCount.textContent = String(visible);
    }
  }

  function showToast(message, warning = false) {
    const toast = document.createElement("div");
    toast.className = warning ? "toast toast-warning" : "toast";
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("class", "icon");
    icon.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", warning ? "#i-zap" : "#i-check");
    icon.append(use);
    const text = document.createElement("span");
    text.textContent = message;
    toast.append(icon, text);
    toastRegion.append(toast);
    window.setTimeout(() => toast.remove(), 4200);
  }

  function openModal({ title, description, rows = [], confirmText = "Close", onConfirm = null }) {
    modalTitle.textContent = title;
    modalDescription.textContent = description;
    modalSummary.replaceChildren();
    rows.forEach(([label, value]) => {
      const row = document.createElement("div");
      const key = document.createElement("span");
      const detail = document.createElement("strong");
      key.textContent = label;
      detail.textContent = value;
      row.append(key, detail);
      modalSummary.append(row);
    });
    modalConfirm.textContent = confirmText;
    modalAction = onConfirm;
    backdrop.hidden = false;
    document.getElementById("modalClose").focus();
  }

  function closeModal() {
    backdrop.hidden = true;
    modalAction = null;
  }

  function applyPreferences(preferences) {
    document.body.classList.toggle("compact-tables", Boolean(preferences.compactTables));
    document.body.classList.toggle("reduce-motion", Boolean(preferences.reduceMotion));
    document.querySelectorAll("[data-setting]").forEach((input) => {
      if (Object.prototype.hasOwnProperty.call(preferences, input.dataset.setting)) {
        input.checked = Boolean(preferences[input.dataset.setting]);
      }
    });
  }

  function readPreferences() {
    const preferences = {};
    document.querySelectorAll("[data-setting]").forEach((input) => {
      preferences[input.dataset.setting] = input.checked;
    });
    return preferences;
  }

  pageLinks.forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      showPage(link.dataset.pageLink);
    });
  });

  document.getElementById("menuToggle").addEventListener("click", () => {
    if (window.matchMedia("(max-width: 850px)").matches) {
      shell.classList.toggle("mobile-nav-open");
    } else {
      shell.classList.toggle("sidebar-collapsed");
      const collapsed = shell.classList.contains("sidebar-collapsed");
      document.getElementById("menuToggle").title = collapsed ? "Développer la navigation" : "Réduire la navigation";
    }
  });
  document.querySelector("[data-close-sidebar]").addEventListener("click", () => shell.classList.remove("mobile-nav-open"));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeModal();
      shell.classList.remove("mobile-nav-open");
    }
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      searchInput.focus();
    }
  });

  searchInput.addEventListener("input", () => filterRows(searchInput.value));
  document.querySelector(".banner-dismiss").addEventListener("click", (event) => {
    event.currentTarget.closest(".demo-banner").remove();
  });
  document.getElementById("notificationButton").addEventListener("click", () => {
    openModal({
      title: "Notifications",
      description: "These example notifications are static. No backend events are being received.",
      rows: [
        ["System", "Backend disconnected"],
        ["Campaign", "Sample campaign state only"],
        ["Findings", "No live findings available"],
      ],
      confirmText: "Got it",
    });
  });
  document.querySelectorAll("[data-demo-action]").forEach((button) => {
    button.addEventListener("click", () => showToast(button.dataset.demoAction, true));
  });

  document.querySelectorAll('input[name="strategy"]').forEach((input) => {
    input.addEventListener("change", () => {
      document.querySelectorAll(".strategy-option").forEach((option) => {
        option.classList.toggle("selected", option.contains(input) && input.checked);
      });
    });
  });

  document.getElementById("campaignForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    if (!form.reportValidity()) return;
    const data = new FormData(form);
    const campaignName = String(data.get("campaignName")).trim();
    if (!campaignName) {
      document.getElementById("campaignName").focus();
      return;
    }
    openModal({
      title: "Campaign configuration preview",
      description: "This is a local preview only. Confirming will not save or run a campaign, contact a target, or call a backend.",
      rows: [
        ["Campaign", campaignName],
        ["Strategy", String(data.get("strategy"))],
        ["Target", `${String(data.get("host"))}:${String(data.get("port"))} (${String(data.get("protocol"))})`],
        ["Test case limit", String(data.get("maxCases"))],
        ["Duration limit", `${String(data.get("duration"))} minutes`],
        ["Execution", "Disabled — demo mode"],
      ],
      confirmText: "Confirm demo",
      onConfirm: () => showToast("Demo preview confirmed. No campaign was saved or executed.", true),
    });
  });

  document.querySelectorAll("[data-severity]").forEach((button) => {
    button.addEventListener("click", () => {
      const severity = button.dataset.severity;
      document.querySelectorAll("[data-severity]").forEach((item) => item.classList.toggle("is-selected", item === button));
      document.querySelectorAll("#page-vulnerabilities tbody tr[data-severity-row]").forEach((row) => {
        row.dataset.severityVisible = String(severity === "all" || row.dataset.severityRow === severity);
      });
      filterRows(searchInput.value);
    });
  });

  document.querySelectorAll("[data-history-filter]").forEach((button) => {
    button.addEventListener("click", () => {
      const filter = button.dataset.historyFilter;
      document.querySelectorAll("[data-history-filter]").forEach((item) => item.classList.toggle("is-selected", item === button));
      document.querySelectorAll("#page-history tbody tr[data-history-status]").forEach((row) => {
        row.dataset.historyVisible = String(filter === "all" || row.dataset.historyStatus === filter);
      });
      filterRows(searchInput.value);
    });
  });

  document.querySelectorAll(".finding-details").forEach((button) => {
    button.addEventListener("click", () => {
      openModal({
        title: button.dataset.finding,
        description: "Illustrative finding for UI preview only. This entry was not discovered or verified by the existing fuzzer.",
        rows: [
          ["Severity", button.dataset.severity],
          ["Record ID", button.closest("tr").querySelector(".table-secondary").textContent.split(" · ")[0]],
          ["Backend status", "Not connected"],
          ["Verification", "Fictional sample"],
        ],
        confirmText: "Close",
      });
    });
  });

  document.querySelectorAll(".row-more").forEach((button) => {
    button.addEventListener("click", () => {
      const row = button.closest("tr");
      openModal({
        title: "Campaign preview",
        description: "Static sample record for interface preview. No campaign details are connected to a backend.",
        rows: [
          ["Campaign", row.querySelector(".table-primary")?.textContent.trim() || "Sample campaign"],
          ["Status", row.querySelector(".status-badge")?.textContent.trim() || "Sample"],
          ["Record source", "Fictional demo data"],
        ],
        confirmText: "Close",
      });
    });
  });

  document.querySelector(".profile-menu").addEventListener("click", () => {
    openModal({
      title: "Workspace options",
      description: "This is a local frontend preview. No account or workspace service is connected.",
      rows: [
        ["Workspace", document.querySelector(".workspace-copy strong").textContent],
        ["Session", "Local demo"],
        ["Backend", "Disconnected"],
      ],
      confirmText: "Close",
    });
  });

  document.getElementById("modalClose").addEventListener("click", closeModal);
  document.getElementById("modalCancel").addEventListener("click", closeModal);
  backdrop.addEventListener("click", (event) => {
    if (event.target === backdrop) closeModal();
  });
  modalConfirm.addEventListener("click", () => {
    const action = modalAction;
    closeModal();
    if (action) action();
  });

  document.querySelectorAll(".settings-nav-link").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      document.querySelectorAll(".settings-nav-link").forEach((item) => item.classList.toggle("is-active", item === link));
      document.querySelector(link.getAttribute("href"))?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  let savedPreferences = {};
  try {
    savedPreferences = JSON.parse(localStorage.getItem("netfuzz-demo-preferences") || "{}");
  } catch (error) {
    console.warn("NetFuzz AI: saved display preferences could not be read.", error);
  }
  applyPreferences(savedPreferences);
  const savedWorkspaceName = typeof savedPreferences.workspaceName === "string" && savedPreferences.workspaceName.trim()
    ? savedPreferences.workspaceName.trim()
    : "Research Lab";
  document.getElementById("workspaceName").value = savedWorkspaceName;
  document.querySelector(".workspace-copy strong").textContent = savedWorkspaceName;
  if (savedPreferences.timeFormat === "12-hour" || savedPreferences.timeFormat === "24-hour") {
    document.getElementById("timeFormat").value = savedPreferences.timeFormat;
  }
  if (pageTitles[savedPreferences.landingPage]) {
    document.getElementById("landingPage").value = savedPreferences.landingPage;
  }

  document.getElementById("saveSettings").addEventListener("click", () => {
    const preferences = readPreferences();
    const workspaceName = document.getElementById("workspaceName").value.trim();
    preferences.workspaceName = workspaceName || "Research Lab";
    preferences.timeFormat = document.getElementById("timeFormat").value;
    preferences.landingPage = document.getElementById("landingPage").value;
    document.getElementById("workspaceName").value = preferences.workspaceName;
    document.querySelector(".workspace-copy strong").textContent = preferences.workspaceName;
    try {
      localStorage.setItem("netfuzz-demo-preferences", JSON.stringify(preferences));
    } catch (error) {
      console.warn("NetFuzz AI: display preferences could not be stored in this browser.", error);
      showToast("Preferences applied for this session, but browser storage is unavailable.", true);
      applyPreferences(preferences);
      return;
    }
    applyPreferences(preferences);
    showToast("Display preferences saved in this browser only.");
  });

  document.getElementById("resetSettings").addEventListener("click", () => {
    try {
      localStorage.removeItem("netfuzz-demo-preferences");
    } catch (error) {
      console.warn("NetFuzz AI: saved preferences could not be removed from browser storage.", error);
    }
    document.getElementById("workspaceName").value = "Research Lab";
    document.querySelector(".workspace-copy strong").textContent = "Research Lab";
    document.getElementById("timeFormat").value = "24-hour";
    document.getElementById("landingPage").value = "overview";
    applyPreferences({
      statusNotifications: true,
      findingNotifications: true,
      compactTables: false,
      reduceMotion: false,
    });
    showToast("Local display preferences reset.");
  });

  showPage(pageTitles[savedPreferences.landingPage] ? savedPreferences.landingPage : "overview");
})();
