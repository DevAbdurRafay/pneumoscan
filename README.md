<div align="center">

<img src="public/images/logo.svg" width="80" alt="PneumoScan logo">

# PneumoScan

**Deep learning based pneumonia screening from chest X-rays**

PneumoScan uses DenseNet121 to analyze chest X-rays, display screening results, and provide guidance through an interactive health assistant.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)

<br><br>

<img src="docs/images/lung-illustration.svg" width="850" alt="Illustrations of normal lungs and an example pneumonia opacity">

*Educational illustrations. The colored patch does not represent a model prediction.*

</div>

## About

PneumoScan is a deep learning project that explores pneumonia screening using chest X-rays.

The model analyzes an uploaded image and provides a screening result. Users can also view a visual attention map and ask the health assistant follow-up questions.

This project is intended for education and research. It cannot diagnose or rule out pneumonia.

## Features

- **X-ray screening:** Upload a chest X-ray for analysis.
- **Deep learning:** Analyze images using a trained DenseNet121 model.
- **Visual attention:** View an overlay showing areas contributing to the model's output.
- **Clinical review guidance:** Receive a review suggestion when screening checks indicate uncertainty.
- **Health assistant:** Ask questions about symptoms, screening results, and general health.
- **Optional image review:** Share an X-ray with the assistant when explicitly selected.
- **Interactive interface:** Use a responsive website built with HTML, CSS, and JavaScript.

## How It Works

1. Upload a chest X-ray.
2. OpenCV prepares the image for analysis.
3. The application checks whether the image is suitable for screening.
4. DenseNet121 analyzes the image.
5. Additional checks may recommend clinical review.
6. The website displays the result and an attention map when available.

Attention maps show model activation. They cannot confirm the presence or location of pneumonia.

## Getting Started

### 1. Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/PneumoScan.git
cd PneumoScan
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

### 2. Download model files

Install Git LFS if needed, then run

```powershell
git lfs install
git lfs pull
```

### 3. Create a virtual environment

Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install scikit-learn==1.6.1
```

The saved screening checks were created with scikit-learn 1.6.1.

### 5. Configure the assistant

Copy the example environment file if you do not already have a `.env` file.

```powershell
Copy-Item .env.example .env
```

Add your API keys to `.env` to enable the assistant.

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Primary text assistant |
| `GEMINI_API_KEY` | Fallback assistant and optional image review |
| `GROQ_MODEL` | Primary text model |
| `GEMINI_MODEL` | Fallback text model |
| `VISION_MODEL` | Image review model |

Keep your `.env` file local.

### 6. Run the website

```powershell
uvicorn api.index:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

The first startup may take a little time while TensorFlow loads the saved model.

## Run Tests

```powershell
python -m unittest api.test_project
```

## Evaluate Screening

To evaluate screening on held-out images, arrange the images under `DATA/adult/NORMAL`, `DATA/adult/PNEUMONIA`, `DATA/child/NORMAL`, and `DATA/child/PNEUMONIA`.

```powershell
python -m api.evaluate_screening DATA
```

The report includes answer coverage, accuracy among answered cases, and incorrect normal predictions.

## Datasets

| Dataset | Use |
|---|---|
| [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | Pediatric chest X-rays |
| [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) | Additional training experiment |
| [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/3) | Original pediatric collection |

The notebook groups lung opacity and COVID-19 labels from the second dataset with pneumonia for the experiment. Patient age could not be confirmed from the available metadata.

Check the original dataset terms before reuse.

## Model References

- [DenseNet: Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993)
- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)

## Limitations

- The model can make incorrect predictions.
- Attention maps may highlight areas outside the lungs.
- The screening checks have not been clinically validated.
- A normal screening result cannot rule out pneumonia.
- The assistant provides educational information and cannot diagnose disease.

For medical diagnosis or treatment, consult a qualified clinician.

## Useful Links

- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [OpenCV](https://docs.opencv.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [scikit-learn](https://scikit-learn.org/)

## Acknowledgements

Thanks to the researchers and contributors who made the public chest X-ray datasets available for research.

The interface uses [Montserrat](https://github.com/JulietaUla/Montserrat) and [Space Grotesk](https://github.com/floriankarsten/space-grotesk).

<div align="center">

**PneumoScan**

Deep learning for chest X-ray screening

</div>
