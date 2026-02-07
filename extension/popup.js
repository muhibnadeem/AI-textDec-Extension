const analyzeBtn = document.getElementById("analyzeBtn");
const resultDiv = document.getElementById("result");

analyzeBtn.addEventListener("click", async () => {
  resultDiv.textContent = "⏳ Getting selected text...";
  resultDiv.className = "";

  const [tab] = await chrome.tabs.query({
    active: true,
    currentWindow: true,
  });

  chrome.scripting.executeScript(
    {
      target: { tabId: tab.id },
      func: () => window.getSelection().toString(),
    },
    async (results) => {
      const selectedText = results?.[0]?.result;

      if (!selectedText || !selectedText.trim()) {
        resultDiv.textContent = "❌ No text selected";
        resultDiv.className = "error";
        return;
      }

      resultDiv.textContent = "⏳ Analyzing...";

      try {
        const res = await fetch("http://127.0.0.1:8000/detect-text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: selectedText }),
        });

        const data = await res.json();

        if (data.is_ai_generated) {
          resultDiv.textContent = `🤖 Likely AI-generated (${data.confidence}%)`;
          resultDiv.className = "ai";
        } else {
          resultDiv.textContent = `🧠 Likely Human-written (${data.confidence}%)`;
          resultDiv.className = "human";
        }
      } catch (err) {
        resultDiv.textContent = "⚠️ Backend not reachable";
        resultDiv.className = "error";
      }
    }
  );
});
