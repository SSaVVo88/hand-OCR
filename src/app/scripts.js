const form = document.getElementById("predictForm");
const input = document.getElementById("fileInput");
const uploadButton = document.getElementById("uploadButton");
const preview = document.getElementById("img_preview");
const submitButton = document.getElementById("submitButton");
const result = document.getElementById("result");
const statusBox = document.getElementById("serverStatus");
const statusOverlay = document.getElementById("serverOverlay");

let serverOK = false;

const HEALTH_URL = "http://127.0.0.1:8000/health";
const PREDICT_URL = "http://127.0.0.1:8000/predict";
const REQUEST_TIMEOUT = 8000; // ms


// Button
uploadButton.addEventListener("click", () => {
    input.click();
});


// Miniaturka
input.addEventListener("change", () => {
    result.textContent = "";
    if (input.files.length === 1) {
        const file = input.files[0];
        const reader = new FileReader();
        reader.onload = e => {
            preview.src = e.target.result;
            preview.style.display = "block";
        };
        reader.readAsDataURL(file);
        submitButton.style.display = "inline-block";
    } else {
        preview.style.display = "none";
        submitButton.style.display = "none";
    }
});


// Submit
form.addEventListener("submit", async (e) => {
    e.preventDefault();

    if (!serverOK) {
        result.textContent = "Server is offline.";
        return;
    }

    if (input.files.length !== 1) {
        result.textContent = "Upload one file.";
        return;
    }

    const formData = new FormData();
    formData.append("file", input.files[0]);

    form.querySelector("button").disabled = true;
    result.textContent = "Processing...";

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT);

    try {
        const response = await fetch(PREDICT_URL, {
            method: "POST",
            body: formData,
            signal: controller.signal
        });

        const data = await response.json();

        if (!response.ok) {
            result.textContent = data.detail || data.message || "Server error.";
            return;
        }

        result.innerHTML =
            `<br>Filename: ${data.filename}<br>
Image width: ${data.size.width}px<br>
Image height: ${data.size.height}px`;

    } catch (err) {
        if (err.name === "AbortError") {
            result.textContent = "Server timeout.";
        } else {
            result.textContent = "Connection error.";
        }
    } finally {
        clearTimeout(timeout);
        form.querySelector("button").disabled = false;
        input.value = "";
        submitButton.style.display = "none";
    }
});

// Status
async function checkServer() {
    try {
        const res = await fetch(HEALTH_URL, { cache: "no-store" });
        if (!res.ok) throw new Error();

        serverOK = true;
        statusBox.style.background = "green";
        statusBox.textContent = "Online";
        statusOverlay.style.opacity = "0";
        setTimeout(() => {
            statusOverlay.style.display = "none";
        }, 500);
    } catch {
        serverOK = false;
        statusBox.style.background = "red";
        statusBox.textContent = "Offline";
        statusOverlay.style.display = "flex";
        setTimeout(() => {
            statusOverlay.style.opacity = "1";
        }, 10);
    }
}



const landing = document.getElementById("landing");
const app = document.getElementById("app");
const startBtn = document.getElementById("startBtn");

startBtn.addEventListener("click", () => {
    landing.style.transition = "opacity 0.5s";
    landing.style.opacity = "0";
    checkServer();

    setTimeout(() => {
        landing.style.display = "none";
        app.style.display = "block";
        setTimeout(() => {
            app.style.opacity = "1";
        }, 10);

        setInterval(checkServer, 2000);
    }, 500);
});


function animateRings() {
    const rings = document.querySelectorAll(".progress");

    rings.forEach((ring, index) => {
        const percent = ring.getAttribute("data-percent");
        const radius = ring.r.baseVal.value;
        const circumference = 2 * Math.PI * radius;

        ring.style.strokeDasharray = circumference;

        const offset = circumference - (percent / 100) * circumference;

        setTimeout(() => {
            ring.style.strokeDashoffset = offset;
        }, 800 + index * 300);

        const percentText = ring.parentElement.nextElementSibling;
        let current = 0;

        const interval = setInterval(() => {
            if (current >= percent) {
                clearInterval(interval);
            } else {
                current++;
                percentText.textContent = current + "%";
            }
        }, 20);
    });
}


window.addEventListener("load", () => {
    animateRings();
});

const sidebar = document.getElementById("sidebar");
const toggleBtn = document.getElementById("sidebarToggle");

toggleBtn.addEventListener("click", () => {
    sidebar.classList.toggle("hidden");
});