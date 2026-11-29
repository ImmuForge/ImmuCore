// ImmuCore frontend logic: validate inputs, call /predict, and render results.

const API_URL = window.location.protocol === "file:" ? "http://localhost:8000" : "";

const FIELD_CONFIG = {
    pregnancies: {
        min: 0,
        max: 20,
        integer: true,
        label: "Pregnancies",
        errorMsg: "Enter a whole number between 0 and 20"
    },
    glucose: {
        min: 0,
        max: 300,
        label: "Glucose",
        errorMsg: "Enter a value between 0 and 300 mg/dL"
    },
    "blood-pressure": {
        min: 0,
        max: 200,
        label: "Blood Pressure",
        errorMsg: "Enter a value between 0 and 200 mm Hg"
    },
    "skin-thickness": {
        min: 0,
        max: 100,
        label: "Skin Thickness",
        errorMsg: "Enter a value between 0 and 100 mm"
    },
    insulin: {
        min: 0,
        max: 900,
        label: "Insulin",
        errorMsg: "Enter a value between 0 and 900 uU/mL"
    },
    bmi: {
        min: 0,
        max: 70,
        label: "BMI",
        errorMsg: "Enter a value between 0 and 70"
    },
    dpf: {
        min: 0,
        max: 2.5,
        label: "Diabetes Pedigree Function",
        errorMsg: "Enter a value between 0 and 2.5"
    },
    age: {
        min: 1,
        max: 120,
        integer: true,
        label: "Age",
        errorMsg: "Enter a whole number age between 1 and 120"
    }
};

const form = document.getElementById("health-form");
const submitBtn = document.getElementById("submit-btn");
const formSection = document.querySelector(".form-section");
const resultsPanel = document.getElementById("results-panel");
const severityBadge = document.getElementById("severity-badge");
const confidenceValue = document.getElementById("confidence-value");
const explanationText = document.getElementById("explanation-text");
const precautionsList = document.getElementById("precautions-list");
const newCheckBtn = document.getElementById("new-check-btn");
const errorBanner = document.getElementById("error-banner");
const errorMessage = document.getElementById("error-message");
const errorDismiss = document.getElementById("error-dismiss");
const apiDisclaimer = document.getElementById("api-disclaimer");
const apiDisclaimerText = document.getElementById("api-disclaimer-text");


function validateForm() {
    const errors = [];

    for (const fieldId in FIELD_CONFIG) {
        const config = FIELD_CONFIG[fieldId];
        const input = document.getElementById(fieldId);
        const value = input.value.trim();

        input.classList.remove("input-error");

        if (value === "") {
            errors.push(config.label + " is required");
            input.classList.add("input-error");
            continue;
        }

        const num = Number(value);
        if (isNaN(num)) {
            errors.push(config.label + " must be a number");
            input.classList.add("input-error");
            continue;
        }

        if (config.integer && !Number.isInteger(num)) {
            errors.push(config.label + " must be a whole number");
            input.classList.add("input-error");
            continue;
        }

        if (num < config.min || num > config.max) {
            errors.push(config.errorMsg);
            input.classList.add("input-error");
        }
    }

    return { isValid: errors.length === 0, errors: errors };
}


function collectFormData() {
    return {
        pregnancies: parseInt(document.getElementById("pregnancies").value, 10),
        glucose: parseFloat(document.getElementById("glucose").value),
        blood_pressure: parseFloat(document.getElementById("blood-pressure").value),
        skin_thickness: parseFloat(document.getElementById("skin-thickness").value),
        insulin: parseFloat(document.getElementById("insulin").value),
        bmi: parseFloat(document.getElementById("bmi").value),
        diabetes_pedigree: parseFloat(document.getElementById("dpf").value),
        age: parseInt(document.getElementById("age").value, 10)
    };
}


function displayResults(result) {
    const badgeLabels = {
        low: "Low Risk",
        moderate: "Moderate Risk",
        high: "High Risk"
    };

    const severity = result.severity || "moderate";
    severityBadge.className = "severity-badge severity-" + severity;
    severityBadge.textContent = badgeLabels[severity] || "Risk Assessment";

    confidenceValue.textContent = (result.confidence * 100).toFixed(0) + "%";
    explanationText.textContent = result.summary || "";

    precautionsList.innerHTML = "";
    const precautions = result.precautions || [];
    for (let i = 0; i < precautions.length; i++) {
        const li = document.createElement("li");
        li.textContent = precautions[i];
        precautionsList.appendChild(li);
    }

    if (result.disclaimer) {
        apiDisclaimerText.textContent = result.disclaimer;
        apiDisclaimer.classList.remove("hidden");
    } else {
        apiDisclaimer.classList.add("hidden");
    }

    formSection.classList.add("hidden");
    resultsPanel.classList.remove("hidden");
    resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}


function showError(message) {
    errorMessage.textContent = message;
    errorBanner.classList.remove("hidden");
    setTimeout(hideError, 8000);
}


function hideError() {
    errorBanner.classList.add("hidden");
}


function setLoading(isLoading) {
    if (isLoading) {
        submitBtn.classList.add("loading");
        submitBtn.disabled = true;
    } else {
        submitBtn.classList.remove("loading");
        submitBtn.disabled = false;
    }
}


form.addEventListener("submit", async function (event) {
    event.preventDefault();
    hideError();

    const validation = validateForm();
    if (!validation.isValid) {
        showError(validation.errors[0]);
        return;
    }

    setLoading(true);

    try {
        const response = await fetch(API_URL + "/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(collectFormData())
        });

        if (!response.ok) {
            const errorData = await response.json();
            let msg = "Server returned an error";
            if (typeof errorData.detail === "string") {
                msg = errorData.detail;
            } else if (Array.isArray(errorData.detail) && errorData.detail.length > 0) {
                msg = errorData.detail[0].msg || msg;
            }
            throw new Error(msg);
        }

        const result = await response.json();
        displayResults(result);
    } catch (error) {
        if (error.message === "Failed to fetch") {
            showError("Could not connect to the server. Make sure the API is running on " + API_URL);
        } else {
            showError("Error: " + error.message);
        }
    } finally {
        setLoading(false);
    }
});


newCheckBtn.addEventListener("click", function () {
    resultsPanel.classList.add("hidden");
    formSection.classList.remove("hidden");
    formSection.scrollIntoView({ behavior: "smooth", block: "start" });
});


form.addEventListener("reset", function () {
    setTimeout(function () {
        const inputs = form.querySelectorAll("input");
        for (let i = 0; i < inputs.length; i++) {
            inputs[i].classList.remove("input-error");
        }
        hideError();
    }, 10);
});


errorDismiss.addEventListener("click", hideError);

const allInputs = form.querySelectorAll("input");
for (let i = 0; i < allInputs.length; i++) {
    allInputs[i].addEventListener("input", function () {
        this.classList.remove("input-error");
    });
}
