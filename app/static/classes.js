(function () {
  const txt = document.getElementById("csvtext"), drop = document.getElementById("drop"), file = document.getElementById("csvfile");
  document.getElementById("sample").addEventListener("click", () => {
    txt.value = JSON.parse(document.getElementById("sampledata").textContent);
    if (!document.getElementById("name").value) document.getElementById("name").value = "Sample class (12 students)";
  });
  document.getElementById("header").addEventListener("click", async (e) => {
    const h = JSON.parse(document.getElementById("headerdata").textContent);
    try { await navigator.clipboard.writeText(h); e.target.textContent = "Header copied"; }
    catch (_) { txt.value = h + "\n"; e.target.textContent = "Header placed in the box"; }
  });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0]; if (!f) return;
    const dt = new DataTransfer(); dt.items.add(f); file.files = dt.files;
    document.getElementById("dropname").textContent = f.name;
  });
})();
