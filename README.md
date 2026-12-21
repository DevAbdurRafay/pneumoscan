<div align="center">

<img src="public/images/logo.svg" width="76" alt="PneumoScan logo">

# PneumoScan

**A chest X-ray screening and guidance app built with TensorFlow and FastAPI.**

Upload an X-ray, explore the model's attention view, and ask the assistant about the screening result.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)

<img src="docs/images/lung-illustration.svg" width="850" alt="Animated illustrations of normal lungs and an example pneumonia opacity">

*Conceptual illustrations. The colored patch is not an X-ray or a prediction.*

</div>

## About

PneumoScan brings a chest X-ray classification model into a small web app. The screening page returns a plain-language result and can show an attention map alongside the uploaded image. When the model is uncertain or its checks disagree, the app recommends clinical review.

The assistant can explain the result and answer general health questions. It can also review an image when the user explicitly chooses to share it with the configured visual service.

**This is an educational research project.** It is not a diagnostic device. An attention map does not establish where disease is present, and a result that does not flag pneumonia cannot rule it out.

## What you can do

- Upload a chest X-ray for screening.
- View the original image and an attention overlay when available.
- See a screening decision and guidance without exposing raw model scores.
- Open the assistant from the result and ask follow-up questions.
- Continue a chat while closing and reopening the assistant during the same page session.

## How it works

The FastAPI backend preprocesses the image and checks whether it is suitable for the model. A DenseNet-based classifier produces a screening score. The app compares the original image with a softened-border version and may recommend review if the decisions differ. It also uses an experimental attention check that can flag some lower-image activation.

These checks are not anatomical segmentation and have not been clinically validated. The assistant provides educational guidance and does not retrain the classifier.

## Getting started

Python 3.12 is recommended for the saved model environment. Install Git LFS if you are cloning the repository so the model files download with the project.

```powershell
git lfs install
git lfs pull
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install scikit-learn==1.6.1
Copy-Item .env.example .env
uvicorn api.index:app --reload
```

Open [localhost:8000](http://127.0.0.1:8000). The first startup may take a little while as TensorFlow loads the saved model. If you already have a local `.env`, keep it and skip the copy command.

### Assistant configuration

Add your own API keys to `.env` to enable chat. The example file lists the available settings.

| Setting | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Primary text assistant |
| `GEMINI_API_KEY` | Fallback text and optional image review |
| `GROQ_MODEL`, `GEMINI_MODEL` | Text model IDs |
| `VISION_MODEL` | Image review model ID |

Chat and image review depend on the configured services and their current availability. Use de-identified images when sharing an image with the assistant.

## Project layout

```text
api/             FastAPI routes, inference and assistant
model/           Saved classifier, gate weights and settings
public/          HTML, CSS, JavaScript and local assets
scripts/         Screening comparison utilities
docs/images/     README illustrations
requirements.txt Python dependencies
```

## Data and model references

The training notebook uses two public collections.

| Collection | Use in the notebook |
| --- | --- |
| [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | Pediatric chest X-rays |
| [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) | Additional images used for the adult-group experiment |
| [Kermany et al. on Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/3) | Original pediatric collection |

The second collection has no age or patient ID column in the notebook's description. The notebook groups lung opacity and COVID-19 labels with pneumonia for the experiment. Those labels are imperfect proxies, and the age group cannot be confirmed from the available metadata. Check each dataset's terms before reuse.

The notebook fine-tunes a [DenseNet](https://arxiv.org/abs/1608.06993) classifier. A [MobileNetV2](https://arxiv.org/abs/1801.04381) feature gate and saved checks run before the screening decision. The attention display is based on class activation from the classifier.

## Running checks

```powershell
python -m unittest test_chatbot_router test_screening test_visual_chat
node --check public/script.js
```

To compare screening behavior on held-out images, arrange them under `DATA/adult/NORMAL`, `DATA/adult/PNEUMONIA`, `DATA/child/NORMAL` and `DATA/child/PNEUMONIA`, then run

```powershell
python -m scripts.evaluate_screening DATA
```

The report includes answer coverage, accuracy among answered cases and false normal counts. Evaluate on independent data before making claims about real-world performance.

## Further reading

- [TensorFlow and Keras](https://www.tensorflow.org/guide/keras)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [OpenCV documentation](https://docs.opencv.org/)
- [Groq model catalog](https://console.groq.com/docs/models)
- [Gemini model catalog](https://ai.google.dev/gemini-api/docs/models)
- [Montserrat](https://github.com/JulietaUla/Montserrat) and [Space Grotesk](https://github.com/floriankarsten/space-grotesk) fonts

The lung illustrations and interface graphics were made for this project. Font license files are in `public/fonts/`.
