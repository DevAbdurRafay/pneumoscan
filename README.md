<div align="center">

<img src="public/images/logo.svg" width="76" alt="PneumoScan logo">

# PneumoScan

**Deep learning based pneumonia screening from chest X-rays**

Upload an X-ray, view the screening result and ask the assistant follow-up questions.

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

<img src="docs/images/lung-illustration.svg" width="850" alt="Illustrations of normal lungs and an example opacity">

*Illustrations for learning. The colored patch is not a model prediction.*

</div>

## About

PneumoScan is a deep learning project that screens chest X-rays for signs of pneumonia. It uses DenseNet121 to analyze images and shows a simple result with guidance.

The app can also display an attention map and open a health assistant for follow-up questions.

This project is for education and research. It cannot diagnose or rule out pneumonia.

## Features

- Upload a chest X-ray for screening.
- View the result and an attention map when available.
- Get a clinical review suggestion when the result is uncertain.
- Ask the assistant about the result or general health topics.
- Optionally share an image with the assistant for educational review.

## How it works

1. Upload a chest X-ray.
2. OpenCV prepares the image for the model.
3. The app checks the image and runs the DenseNet121 classifier.
4. The app displays the screening result and any available attention map.

An attention map shows model activation. It does not confirm where disease is present.

## Project files

```text
api/             Backend, model inference and assistant
model/           Saved model and supporting files
public/          Website files and images
scripts/         Screening evaluation utility
docs/images/     README illustration
requirements.txt Python dependencies
```

## Run locally

Install Python 3.12 and Git LFS, then clone the repository. In PowerShell, open the project folder and run

```powershell
git lfs install
git lfs pull
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install scikit-learn==1.6.1
```

To enable the assistant, copy `.env.example` to `.env` and add your API keys. Skip the copy if you already have a local `.env`.

```powershell
Copy-Item .env.example .env
```

Start the app

```powershell
uvicorn api.index:app --reload
```

Open http://127.0.0.1:8000 in your browser. The first startup may take a little time while the model loads.

## Datasets

The training notebook uses these public datasets

- [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) for pediatric X-rays.
- [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) for an additional experiment.

The second dataset does not establish patient age in the notebook's description. The experiment groups lung opacity and COVID-19 labels with pneumonia, so its results need careful interpretation.

The original pediatric collection is available on [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/3). Check dataset terms before reuse.

## Model references

- [DenseNet](https://arxiv.org/abs/1608.06993)
- [MobileNetV2](https://arxiv.org/abs/1801.04381)

## Limitations

- The model can make mistakes.
- Attention maps may highlight areas outside the lungs.
- A result that does not flag pneumonia cannot rule it out.
- The screening checks need independent clinical validation.

Consult a qualified clinician for diagnosis or treatment.
