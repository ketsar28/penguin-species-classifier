# 🐧 Penguin Species Classifier

![Streamlit](https://img.shields.io/badge/Streamlit-1.45.1-FF4B4B?logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

## 📌 Overview

**Penguin Species Classifier** is an interactive Machine Learning web application built with **Streamlit** that predicts penguin species based on their physical characteristics. Using the renowned **Palmer Penguins Dataset** and powered by a **Random Forest Classifier**, this application provides accurate species predictions with probability scores displayed in an intuitive, user-friendly interface.

### 🎯 Key Highlights
- **Real-time predictions** with interactive input controls
- **Visual data exploration** with scatter plots and charts
- **Probabilistic outputs** showing confidence levels for each species
- **Fully deployable** on Streamlit Cloud
- **Clean and intuitive UI** with expandable sections

---

## 🚀 Features

✨ **Interactive User Interface**
- Sidebar input controls for all penguin measurements
- Real-time species prediction as you adjust parameters
- Visual feedback with progress bars showing prediction probabilities

📊 **Data Visualization**
- Scatter chart visualization of penguin characteristics
- Data exploration with expandable sections
- Display of raw data, encoded features, and predictions

🧠 **Machine Learning**
- Random Forest Classifier for robust predictions
- Automatic one-hot encoding for categorical variables
- Three penguin species classification: Adelie, Chinstrap, and Gentoo

🎨 **Professional Design**
- Clean and modern interface
- Responsive layout
- Indonesian language support

---

## 🛠️ Technology Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.9+ | Core programming language |
| Streamlit | 1.45.1 | Web application framework |
| scikit-learn | 1.5.2 | Machine Learning library |
| pandas | 2.2.3 | Data manipulation |
| NumPy | 2.1.3 | Numerical computing |
| Pillow | 11.1.0 | Image processing |

---

## 📥 Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
```bash
git clone https://github.com/ketsar28/penguin-species-classifier.git
cd penguin-species-classifier
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the application**
```bash
streamlit run app.py
```

5. **Access the app**
   - Open your browser and navigate to `http://localhost:8501`

---

## 🎮 Usage

### Input Parameters

The application accepts the following penguin characteristics:

| Parameter | Description | Range |
|-----------|-------------|-------|
| **Island** | Origin island of the penguin | Biscoe, Torgersen, Dream |
| **Bill Length (mm)** | Length of the penguin's bill | 32.1 - 59.6 mm |
| **Bill Depth (mm)** | Depth of the penguin's bill | 13.1 - 21.5 mm |
| **Flipper Length (mm)** | Length of the flipper | 172 - 231 mm |
| **Body Mass (g)** | Weight of the penguin | 2700 - 6300 g |
| **Sex** | Gender of the penguin | Male, Female |

### Predicted Species

The model classifies penguins into three species:
- **Adelie** - Small penguins found on all three islands
- **Chinstrap** - Distinguished by the narrow black band under their heads
- **Gentoo** - Largest of the three species with a white stripe across the head

### How to Use

1. **Adjust the parameters** using the sidebar controls
2. **View the prediction** in real-time as you change values
3. **Explore the data** by expanding the information sections
4. **Check probabilities** to see the model's confidence for each species

---

## 📊 Dataset

This project uses the **Palmer Penguins Dataset**, a modern alternative to the classic Iris dataset.

**Dataset Details:**
- **Source**: [Palmer Penguins by Allison Horst](https://allisonhorst.github.io/palmerpenguins/)
- **Species**: 3 (Adelie, Chinstrap, Gentoo)
- **Features**: 6 (island, bill length, bill depth, flipper length, body mass, sex)
- **Observations**: 344 penguins

**Dataset Citation:**
```
Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago (Antarctica)
penguin data. R package version 0.1.0. https://allisonhorst.github.io/palmerpenguins/
```

---

## 📁 Project Structure

```
penguin-species-classifier/
│
├── app.py                 # Main Streamlit application
├── penguin.csv           # Palmer Penguins dataset
├── penguin.jpg           # Penguin image for UI
├── requirements.txt      # Python dependencies
└── README.md            # Project documentation
```

---

## 🔬 Model Information

**Algorithm**: Random Forest Classifier

**Why Random Forest?**
- Robust to overfitting
- Handles non-linear relationships
- Provides feature importance
- Excellent for classification tasks

**Features Used:**
- Island (categorical - one-hot encoded)
- Bill length (numerical)
- Bill depth (numerical)
- Flipper length (numerical)
- Body mass (numerical)
- Sex (categorical - one-hot encoded)

---

## 🌐 Live Demo

Try the live application here:
- **Streamlit Cloud**: [https://share.streamlit.io/user/ketsar28](https://share.streamlit.io/user/ketsar28)

---

## 🚀 Deployment

### Deploy to Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io/)
3. Connect your GitHub repository
4. Select the main file (`app.py`)
5. Click Deploy!

### Environment Variables
No environment variables required for this project.

---

## 🤝 Connect with Me

I'm passionate about Machine Learning, Data Science, and AI! Let's connect and collaborate:

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-ketsar28-181717?style=for-the-badge&logo=github)](https://github.com/ketsar28/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Ketsar_Ali-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/ketsarali/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-ketsar-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/ketsar)
[![Streamlit](https://img.shields.io/badge/Streamlit-ketsar28-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://share.streamlit.io/user/ketsar28)
[![Instagram](https://img.shields.io/badge/Instagram-ketsar.aaw-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://www.instagram.com/ketsar.aaw/)
[![WhatsApp](https://img.shields.io/badge/WhatsApp-Contact_Me-25D366?style=for-the-badge&logo=whatsapp&logoColor=white)](https://api.whatsapp.com/send/?phone=6285155343380&text=Hello%20Ketsar!)

</div>

---

## 📝 Future Enhancements

- [ ] Add more machine learning models (SVM, XGBoost, Neural Networks)
- [ ] Model comparison functionality
- [ ] Feature importance visualization
- [ ] Model performance metrics display
- [ ] Export predictions to CSV
- [ ] Add data upload functionality for batch predictions
- [ ] Implement model retraining capability
- [ ] Add multilingual support (English/Indonesian toggle)

---

## 🐛 Issues & Contributions

Found a bug or have a feature request? Feel free to:
- Open an issue on [GitHub Issues](https://github.com/ketsar28/penguin-species-classifier/issues)
- Submit a pull request
- Contact me via [WhatsApp](https://api.whatsapp.com/send/?phone=6285155343380&text=Hello%20Ketsar!)

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Ketsar Ali**

Data Scientist | Machine Learning Enthusiast | AI Developer

This project was created and developed by Ketsar Ali as part of a personal portfolio demonstrating machine learning capabilities and web application development using modern Python frameworks.

---

## 🙏 Acknowledgments

- **Palmer Penguins Dataset** by Allison Horst, Alison Hill, and Kristen Gorman
- **Streamlit** team for the amazing framework
- **scikit-learn** community for the ML tools
- Open source community for continuous inspiration

---

## 📊 Project Stats

![GitHub repo size](https://img.shields.io/github/repo-size/ketsar28/penguin-species-classifier)
![GitHub stars](https://img.shields.io/github/stars/ketsar28/penguin-species-classifier?style=social)
![GitHub forks](https://img.shields.io/github/forks/ketsar28/penguin-species-classifier?style=social)

---

<div align="center">

### ⭐ If you find this project useful, please give it a star!

**Made with ❤️ by Ketsar Ali**

**© 2025 Ketsar Ali. All Rights Reserved.**

</div>
