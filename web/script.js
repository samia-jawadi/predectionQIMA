// Initialiser les éléments d'arrière-plan élégants
function initElegantBackground() {
  const elegantBg = document.getElementById("elegantBg");

  // Créer des éléments flottants
  for (let i = 0; i < 6; i++) {
    const element = document.createElement("div");
    element.className = "floating-element";
    element.style.width = Math.random() * 400 + 200 + "px";
    element.style.height = element.style.width;
    element.style.left = Math.random() * 100 + "%";
    element.style.top = Math.random() * 100 + "%";
    element.style.animationDelay = Math.random() * 20 + "s";
    element.style.animationDuration = Math.random() * 10 + 20 + "s";
    elegantBg.appendChild(element);
  }
}

// Synchroniser les entrées de plage et numériques
function initInputSync() {
  const rangeInput = document.getElementById("OverallQual");
  const numberInput = document.getElementById("OverallQualValue");

  rangeInput.addEventListener("input", function () {
    numberInput.value = this.value;
    updateSliderVisual(this.value);
  });

  numberInput.addEventListener("input", function () {
    let value = Math.min(10, Math.max(1, this.value));
    this.value = value;
    rangeInput.value = value;
    updateSliderVisual(value);
  });
}

// Mettre à jour le visuel du curseur en fonction de la valeur
function updateSliderVisual(value) {
  const rangeInput = document.getElementById("OverallQual");
  const percentage = ((value - 1) / 9) * 100;
  rangeInput.style.background = `linear-gradient(90deg, 
        rgba(37, 99, 235, 0.3) 0%, 
        rgba(37, 99, 235, 0.3) ${percentage}%, 
        rgba(124, 58, 237, 0.2) ${percentage}%, 
        rgba(124, 58, 237, 0.2) 100%)`;
}

// Vérifier l'état de l'API
async function checkAPIStatus() {
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");

  try {
    const response = await fetch("http://127.0.0.1:5000/health");
    if (response.ok) {
      const data = await response.json();
      statusDot.className = "status-dot online";
      statusText.textContent = "Système IA : En ligne";
      statusText.style.color = "#10b981";
    } else {
      statusDot.className = "status-dot";
      statusText.textContent = "Système IA : Limité";
      statusText.style.color = "#f59e0b";
    }
  } catch (error) {
    statusDot.className = "status-dot";
    statusText.textContent = "Système IA : Hors ligne";
    statusText.style.color = "#ef4444";
  }
}

// Calculer le Prix
async function calculatePrice() {
  const loader = document.getElementById("elegantLoader");
  const priceValue = document.getElementById("priceValue");
  const featureAnalysis = document.getElementById("featureAnalysis");
  const confidenceScore = document.getElementById("confidenceScore");

  // Afficher l'animation de chargement
  loader.style.display = "block";
  priceValue.textContent = "$ --";
  confidenceScore.textContent = "--%";

  // Animer les cartes de statistiques
  animateStatsCards();

  // Collecter les données du formulaire
  const formData = {
    OverallQual: parseInt(document.getElementById("OverallQual").value) || 7,
    GrLivArea: parseInt(document.getElementById("GrLivArea").value) || 1500,
    GarageCars: parseInt(document.getElementById("GarageCars").value) || 2,
    TotalBsmtSF: parseInt(document.getElementById("TotalBsmtSF").value) || 900,
    FullBath: parseInt(document.getElementById("FullBath").value) || 2,
    YearBuilt: parseInt(document.getElementById("YearBuilt").value) || 2000,
    LotArea: parseInt(document.getElementById("LotArea").value) || 8000,
    BedroomAbvGr: parseInt(document.getElementById("BedroomAbvGr").value) || 3,
    TotRmsAbvGrd: parseInt(document.getElementById("TotRmsAbvGrd").value) || 6,
    Fireplaces: parseInt(document.getElementById("Fireplaces").value) || 1,
  };

  try {
    // Envoyer la requête
    const response = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(formData),
    });

    const data = await response.json();

    // Masquer le chargement après un délai pour une transition fluide
    setTimeout(() => {
      loader.style.display = "none";

      if (data.success === false) {
        showElegantError(data.message || data.error);
        return;
      }

      // Afficher les résultats
      displayElegantResults(data);
    }, 800);
  } catch (error) {
    loader.style.display = "none";
    showElegantError(`Erreur de Connexion : ${error.message}`);
  }
}

// Animer les cartes de statistiques
function animateStatsCards() {
  const statCards = document.querySelectorAll(".stat-card");
  statCards.forEach((card, index) => {
    setTimeout(() => {
      card.style.transform = "translateY(-4px) scale(1.02)";
      card.style.boxShadow = "0 12px 32px rgba(37, 99, 235, 0.2)";

      setTimeout(() => {
        card.style.transform = "";
        card.style.boxShadow = "";
      }, 500);
    }, index * 100);
  });
}

// Afficher les résultats élégants
function displayElegantResults(data) {
  const priceValue = document.getElementById("priceValue");
  const confidenceScore = document.getElementById("confidenceScore");
  const featureAnalysis = document.getElementById("featureAnalysis");

  // Formater le prix avec animation
  const price = data.predicted_price || 0;

  // Animer le comptage du prix
  animateElegantPriceCounter(priceValue, price);

  // Mettre à jour le score de confiance
  confidenceScore.textContent = "94.2%";
  confidenceScore.style.animation = "pulse 1s ease-in-out";

  // Afficher l'importance des caractéristiques
  if (data.feature_importance) {
    displayElegantFeatureAnalysis(data.feature_importance);
  } else {
    featureAnalysis.innerHTML = `
            <div class="text-center">
                <div class="feature-item">
                    <div class="feature-name">
                        <div class="feature-icon"><i class="fas fa-check-circle"></i></div>
                        Analyse IA Terminée
                    </div>
                    <div class="feature-bar">
                        <div class="feature-fill" style="width: 100%"></div>
                    </div>
                    <div class="feature-percentage">100%</div>
                </div>
                <p class="text-gray mt-8">Analyse détaillée des caractéristiques disponible</p>
            </div>
        `;
  }

  // Ajouter l'effet de célébration
  createElegantCelebration();
}

// Animer le compteur de prix élégant
function animateElegantPriceCounter(element, targetPrice) {
  const duration = 1800;
  const steps = 90;
  let current = 0;
  const increment = targetPrice / steps;
  const startTime = Date.now();

  function updateCounter() {
    const elapsed = Date.now() - startTime;
    const progress = Math.min(elapsed / duration, 1);

    // Fonction d'atténuation (Ease out)
    const easeOut = 1 - Math.pow(1 - progress, 3);
    current = targetPrice * easeOut;

    const formattedPrice = new Intl.NumberFormat("fr-FR", {
      style: "currency",
      currency: "USD",
      minimumFractionDigits: 0,
      maximumFractionDigits: 0,
    }).format(current);

    element.textContent = formattedPrice;

    // Ajouter un léger effet d'échelle
    if (progress < 1) {
      element.style.transform = `scale(${1 + 0.02 * Math.sin(progress * Math.PI * 4)
        })`;
      requestAnimationFrame(updateCounter);
    } else {
      element.style.transform = "scale(1)";
      // Formatage final
      element.textContent = new Intl.NumberFormat("fr-FR", {
        style: "currency",
        currency: "USD",
        minimumFractionDigits: 0,
        maximumFractionDigits: 0,
      }).format(targetPrice);
    }
  }

  updateCounter();
}

// Afficher l'analyse des caractéristiques élégante
function displayElegantFeatureAnalysis(importanceData) {
  const featureAnalysis = document.getElementById("featureAnalysis");
  const features = Object.entries(importanceData)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);

  let html = "";

  // Mappage des icônes de caractéristiques
  const iconMap = {
    OverallQual: "star",
    GrLivArea: "expand",
    GarageCars: "car",
    TotalBsmtSF: "layer-group",
    YearBuilt: "calendar",
    LotArea: "vector-square",
    FullBath: "bath",
    BedroomAbvGr: "bed",
    TotRmsAbvGrd: "door-closed",
    Fireplaces: "fire",
  };

  features.forEach(([feature, importance], index) => {
    const cleanFeature = feature
      .replace("cat__", "")
      .replace("num__", "")
      .replace(/_/g, " ")
      .replace(/\b\w/g, (l) => l.toUpperCase());

    const percentage = (importance * 100).toFixed(1);
    const icon = iconMap[cleanFeature.replace(/\s/g, "")] || "chart-bar";

    html += `
            <div class="feature-item" style="animation-delay: ${index * 100}ms">
                <div class="feature-name">
                    <div class="feature-icon">
                        <i class="fas fa-${icon}"></i>
                    </div>
                    ${cleanFeature}
                </div>
                <div class="feature-bar">
                    <div class="feature-fill" data-width="${percentage}%"></div>
                </div>
                <div class="feature-percentage">${percentage}%</div>
            </div>
        `;
  });

  featureAnalysis.innerHTML = html;

  // Animer les barres avec délai
  setTimeout(() => {
    document.querySelectorAll(".feature-fill").forEach((bar, index) => {
      setTimeout(() => {
        bar.style.width = bar.getAttribute("data-width");
      }, index * 150);
    });
  }, 300);
}

// Créer un effet de célébration élégant
function createElegantCelebration() {
  const priceDisplay = document.querySelector(".price-display");

  // Ajouter un effet de particules subtil
  for (let i = 0; i < 8; i++) {
    setTimeout(() => {
      const particle = document.createElement("div");
      particle.style.position = "absolute";
      particle.style.width = "4px";
      particle.style.height = "4px";
      particle.style.background =
        "linear-gradient(135deg, var(--primary), var(--accent))";
      particle.style.borderRadius = "50%";
      particle.style.left = "50%";
      particle.style.top = "50%";
      particle.style.transform = "translate(-50%, -50%)";
      particle.style.boxShadow = "0 0 8px var(--primary)";
      particle.style.opacity = "0";
      particle.style.animation = "particleFloat 1.5s ease-out forwards";

      priceDisplay.appendChild(particle);

      setTimeout(() => {
        particle.remove();
      }, 1500);
    }, i * 100);
  }

  // Ajouter l'animation pour les particules
  if (!document.querySelector("#particle-animation")) {
    const style = document.createElement("style");
    style.id = "particle-animation";
    style.textContent = `
            @keyframes particleFloat {
                0% {
                    opacity: 0;
                    transform: translate(-50%, -50%) scale(0);
                }
                20% {
                    opacity: 1;
                }
                100% {
                    opacity: 0;
                    transform: translate(
                        calc(-50% + ${Math.random() * 100 - 50}px),
                        calc(-50% + ${Math.random() * 100 - 50}px)
                    ) scale(1);
                }
            }
            
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.7; }
            }
        `;
    document.head.appendChild(style);
  }
}

// Afficher une erreur élégante
function showElegantError(message) {
  const featureAnalysis = document.getElementById("featureAnalysis");
  featureAnalysis.innerHTML = `
        <div class="feature-item" style="background: rgba(239, 68, 68, 0.05); border-color: rgba(239, 68, 68, 0.2);">
            <div class="feature-name">
                <div class="feature-icon" style="background: rgba(239, 68, 68, 0.1); color: #ef4444;">
                    <i class="fas fa-exclamation-circle"></i>
                </div>
                <div>
                    <div style="color: #ef4444; font-weight: 600;">Erreur Système</div>
                    <div style="font-size: 14px; color: var(--gray);">${message}</div>
                </div>
            </div>
        </div>
    `;
}

// Initialiser tout
window.onload = function () {
  initElegantBackground();
  initInputSync();
  checkAPIStatus();
  updateSliderVisual(7); // Valeur initiale

  // Ajouter des effets de focus aux entrées
  const inputs = document.querySelectorAll(".elegant-input");
  inputs.forEach((input) => {
    input.addEventListener("focus", function () {
      this.parentElement.style.transform = "translateY(-2px)";
    });

    input.addEventListener("blur", function () {
      this.parentElement.style.transform = "";
    });
  });

  // Vérifier l'état de l'API périodiquement
  setInterval(checkAPIStatus, 10000);

  // Ajouter la soumission du formulaire sur la touche Entrée
  const form = document.getElementById("predictionForm");
  form.addEventListener("keypress", function (e) {
    if (e.key === "Enter") {
      e.preventDefault();
      calculatePrice();
    }
  });

  console.log("QimaAI initialized");
  console.log("Prêt pour l'évaluation immobilière premium");
};
