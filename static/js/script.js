
const uploadInput = document.getElementById("imageInput");
const dropZone = document.getElementById("dropZone");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");
const browseButton = document.getElementById("browseButton");
const predictButton = document.getElementById("predictButton");
const removeButton = document.getElementById("removeButton");
const uploadPlaceholder = dropZone.querySelector(".upload-content");

const emptyResults = document.getElementById("emptyResults");
const resultsContainer = document.getElementById("resultsContainer");
const statusMessage = document.getElementById("statusMessage");

let selectedFile = null;

browseButton.addEventListener("click", () => uploadInput.click());

uploadInput.addEventListener("change", (event) => {
    handleFile(event.target.files[0]);
});

dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
    handleFile(event.dataTransfer.files[0]);
});

function handleFile(file) {
    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png", "image/webp"];

    if (!allowedTypes.includes(file.type)) {
        showStatus("Please upload a JPG, PNG, or WEBP image.", true);
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showStatus("Image must be smaller than 10 MB.", true);
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = (event) => {
        previewImage.src = event.target.result;

        uploadPlaceholder.classList.add("hidden");
        previewContainer.classList.remove("hidden");

        predictButton.disabled = false;
        predictButton.innerHTML = "Analyze flower <span>→</span>";

        emptyResults.classList.remove("hidden");
        resultsContainer.classList.add("hidden");

        statusMessage.textContent = "";
    };

    reader.readAsDataURL(file);
}

removeButton.addEventListener("click", () => {
    selectedFile = null;
    uploadInput.value = "";
    previewImage.src = "";

    previewContainer.classList.add("hidden");
    uploadPlaceholder.classList.remove("hidden");

    predictButton.disabled = true;

    emptyResults.classList.remove("hidden");
    resultsContainer.classList.add("hidden");

    statusMessage.textContent = "";
});

predictButton.addEventListener("click", async () => {
    if (!selectedFile) return;

    predictButton.disabled = true;
    predictButton.innerHTML = "Analyzing...";

    showStatus("Our AI models are analyzing your flower.");

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        displayResults(data);

        showStatus("Analysis completed successfully.");

    } catch (error) {
        showStatus(error.message, true);

    } finally {
        predictButton.disabled = false;
        predictButton.innerHTML = "Analyze flower <span>→</span>";
    }
});

function displayResults(data) {
    emptyResults.classList.add("hidden");
    resultsContainer.classList.remove("hidden");

    document.getElementById("cnnFlower").textContent =
        data.cnn.flower;

    document.getElementById("cnnConfidence").textContent =
        `${Number(data.cnn.confidence).toFixed(2)}%`;

    document.getElementById("cnnBar").style.width =
        `${data.cnn.confidence}%`;

    document.getElementById("mobilenetFlower").textContent =
        data.mobilenet.flower;

    document.getElementById("mobilenetConfidence").textContent =
        `${Number(data.mobilenet.confidence).toFixed(2)}%`;

    document.getElementById("mobilenetBar").style.width =
        `${data.mobilenet.confidence}%`;

    const comparison = document.getElementById("comparisonMessage");

    if (data.cnn.flower === data.mobilenet.flower) {
        comparison.textContent =
            `Both models agree! The predicted flower is ${data.cnn.flower}.`;
    } else {
        comparison.textContent =
            `The models disagree. CNN predicts ${data.cnn.flower}, while MobileNetV2 predicts ${data.mobilenet.flower}.`;
    }
}

function showStatus(message, isError = false) {
    statusMessage.textContent = message;
    statusMessage.style.color = isError ? "#b34d42" : "#547456";
}
