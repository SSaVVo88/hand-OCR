const input = document.getElementById("fileInput");
const uploadButton = document.getElementById("uploadButton");
const statusBox = document.getElementById("serverStatus");
const statusOverlay = document.getElementById("serverOverlay");
const chatMessages = document.getElementById("chatMessages");
const sessionList = document.getElementById("sessionList");
const addSessionBtn = document.getElementById("addSessionBtn");

let currentSession = "session1";

let chats = {
    session1: []
};

let serverOK = false;
loadChatsFromStorage();

const HEALTH_URL = "http://127.0.0.1:8000/health";
const PREDICT_URL = "http://127.0.0.1:8000/predict";
const REQUEST_TIMEOUT = 8000; // ms


// Button
uploadButton.addEventListener("click", () => {
    input.click();
});


// CHAT IMAGE FLOW
input.addEventListener("change", async () => {

    if (!serverOK) {
        addBotMessage("Server is offline.");
        return;
    }

    if (input.files.length !== 1) {
        return;
    }

    const file = input.files[0];

    // USER MESSAGE
    const reader = new FileReader();

    reader.onload = async (e) => {

        addUserImage(e.target.result);

        const loadingBubble = addBotLoading();

        const formData = new FormData();
        formData.append("file", file);

        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT);

        try {

            uploadButton.disabled = true;

            const response = await fetch(PREDICT_URL, {
                method: "POST",
                body: formData,
                signal: controller.signal
            });

            const data = await response.json();

            loadingBubble.remove();

            if (!response.ok) {
                addBotMessage(
                    data.detail ||
                    data.message ||
                    "Server error."
                );
                return;
            }

            addBotMessage(`
                <strong>Prediction: </strong>
                ${data.prediction}
                ${data.confidence
                    ? `<br><strong>Confidence:</strong> ${data.confidence}%`
                    : ""
                }
            `);

        } catch (err) {

            loadingBubble.remove();

            if (err.name === "AbortError") {
                addBotMessage("Server timeout.");
            } else {
                addBotMessage("Connection error.");
            }

        } finally {

            clearTimeout(timeout);

            uploadButton.disabled = false;
            input.value = "";

            scrollChatToBottom();
        }
    };

    reader.readAsDataURL(file);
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
const landingAlreadyShown =
    localStorage.getItem("landingShown");

startBtn.addEventListener("click", () => {

    localStorage.setItem(
        "landingShown",
        "true"
    );

    openApp();
});

function openApp() {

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
}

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

    renderCurrentSession();

    if (landingAlreadyShown === "true") {

        landing.style.display = "none";

        app.style.display = "block";

        app.style.opacity = "1";

        checkServer();

        setInterval(checkServer, 2000);

    } else {

        animateRings();
    }
});

const sidebar = document.getElementById("sidebar");
const toggleBtn = document.getElementById("sidebarToggle");

toggleBtn.addEventListener("click", () => {
    sidebar.classList.toggle("hidden");
});


function scrollChatToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addUserImage(src) {

    chats[currentSession].push({
        type: "user-image",
        content: src
    });

    saveChatsToStorage();

    renderUserImage(src);

    scrollChatToBottom();
}

function addBotMessage(text) {

    chats[currentSession].push({
        type: "bot-message",
        content: text
    });

    saveChatsToStorage();

    renderBotMessage(text);

    scrollChatToBottom();
}

function addBotLoading() {

    const wrapper = document.createElement("div");
    wrapper.className = "message-row bot-row";

    const bubble = document.createElement("div");
    bubble.className = "message bot-message loading-message";

    bubble.innerHTML = `
        <div class="typing">
            <span></span>
            <span></span>
            <span></span>
        </div>
    `;

    wrapper.appendChild(bubble);

    chatMessages.appendChild(wrapper);

    scrollChatToBottom();

    return wrapper;
}

function saveChatsToStorage() {

    localStorage.setItem(
        "handocr_chats",
        JSON.stringify(chats)
    );

    localStorage.setItem(
        "handocr_current_session",
        currentSession
    );
}

function loadChatsFromStorage() {

    const savedChats =
        localStorage.getItem("handocr_chats");

    const savedSession =
        localStorage.getItem("handocr_current_session");

    if (savedChats) {

        chats = JSON.parse(savedChats);

        const keys = Object.keys(chats);

        if (keys.length === 0) {
            chats = {
                session1: []
            };
        }

    } else {

        chats = {
            session1: []
        };
    }

    if (
        savedSession &&
        chats[savedSession]
    ) {
        currentSession = savedSession;
    } else {
        currentSession = Object.keys(chats)[0];
    }
}

function getNextSessionNumber() {

    const numbers = Object.keys(chats)
        .map(key =>
            parseInt(
                key.replace("session", "")
            )
        );

    return Math.max(...numbers, 0) + 1;
}


function createSession() {

    const sessionKeys =
        Object.keys(chats);

    const lastSession =
        sessionKeys[sessionKeys.length - 1];

    if (
        lastSession &&
        chats[lastSession].length === 0
    ) {
        return;
    }

    const number =
        getNextSessionNumber();

    const sessionId =
        `session${number}`;

    chats[sessionId] = [];

    currentSession = sessionId;

    saveChatsToStorage();

    renderSessionList();

    renderCurrentSession();
}


function deleteSession(sessionId) {

    if (
        Object.keys(chats).length === 1
    ) {
        return;
    }

    delete chats[sessionId];

    const remaining =
        Object.keys(chats);

    if (
        currentSession === sessionId
    ) {
        currentSession =
            remaining[remaining.length - 1];
    }

    saveChatsToStorage();

    renderSessionList();

    renderCurrentSession();
}

function renderSessionList() {

    sessionList.innerHTML = "";

    Object.keys(chats).forEach((sessionId, index) => {

        const li =
            document.createElement("li");

        li.className =
        sessionId === currentSession
            ? "session-item active"
            : "session-item inactive";

        li.dataset.session = sessionId;

        li.innerHTML = `
            <span class="session-label">
                Session ${index + 1}
            </span>

            <button
                class="delete-session"
                data-delete="${sessionId}">
                ×
            </button>
        `;

        li.addEventListener("click", () => {
            switchSession(sessionId);
        });

        li.querySelector(".delete-session")
            .addEventListener("click", (e) => {

                e.stopPropagation();

                deleteSession(sessionId);
            });

        sessionList.appendChild(li);
    });
}

function renderCurrentSession() {

    chatMessages.innerHTML = "";

    const messages = chats[currentSession] || [];;

    messages.forEach((msg) => {

        if (msg.type === "user-image") {
            renderUserImage(msg.content);
        }

        if (msg.type === "bot-message") {
            renderBotMessage(msg.content);
        }
    });

    updateSessionUI();

    scrollChatToBottom();
}

function updateSessionUI() {
    renderSessionList();
}

function switchSession(sessionName) {

    currentSession = sessionName;

    saveChatsToStorage();

    renderCurrentSession();
}

addSessionBtn.addEventListener(
    "click",
    createSession
);

function renderUserImage(src) {

    const wrapper = document.createElement("div");
    wrapper.className = "message-row user-row";

    const bubble = document.createElement("div");
    bubble.className = "message user-message";

    const img = document.createElement("img");
    img.src = src;

    bubble.appendChild(img);
    wrapper.appendChild(bubble);

    chatMessages.appendChild(wrapper);
}

function renderBotMessage(text) {

    const wrapper = document.createElement("div");
    wrapper.className = "message-row bot-row";

    const bubble = document.createElement("div");
    bubble.className = "message bot-message";

    bubble.innerHTML = text;

    wrapper.appendChild(bubble);

    chatMessages.appendChild(wrapper);
}