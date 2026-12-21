import os
import re


def reply_language(text):
    if re.search(r"[\u0600-\u06ff]", text):
        return "urdu"
    if re.search(r"\b(mujhe|mujhay|kya|kia|kyun|kaise|kese|mera|meri|hain|hoon|nahi|nahin|khansi|bukhar|saans|karun|karoon|batao|chahiye|mein|main)\b", text, re.I):
        return "roman"
    return "english"


def normalize(text):
    text = re.sub(r"[^\w\s]", " ", text.lower())
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return " ".join(text.split())


RED_FLAGS = [
    r"cannot breathe|can t breathe|unable to breathe|struggling to breathe|severe shortness of breath",
    r"saans (?:nahi|nahin|nai) aa rahi|saans lene mein (?:shadeed|bohat) (?:takleef|mushkil)|saans phool rahi",
    r"blue lips|gr[ae]y lips|blue face|hont neel[aeiy]|chehra neela",
    r"severe chest pain|seene mein shadeed dard|seene mein bohat dard",
    r"coughing (?:up )?blood|coughing up blood|khansi mein khoon|khoon ki khansi",
    r"unconscious|fainted|sudden confusion|behosh|hosh mein nahi|ulti baatein",
]


def emergency_notice(message, history):
    recent = [m.get("content", "") for m in history[-6:] if isinstance(m, dict) and m.get("role") == "user"]
    for text in [message, *recent]:
        if not isinstance(text, str):
            continue
        urdu_flags = re.search(
            r"سانس (?:نہیں|لینے میں (?:شدید|بہت) (?:تکلیف|مشکل))|"
            r"سینے میں (?:شدید|بہت) درد|ہونٹ نیلے|کھانسی میں خون|بے ہوش",
            text)
        text = normalize(text)
        flagged = urdu_flags or any(re.search(r"\b(?:" + pattern + r")\b", text) for pattern in RED_FLAGS)
        child = re.search(r"\b(baby|infant|child|bacha|bachay|bachche|bachi)\b", text)
        symptom = re.search(r"fast breathing|struggling to feed|very sleepy|saans tez|doodh nahi pee|bohat sust", text)
        if flagged or (child and symptom):
            language = reply_language(message)
            notices = {
                "roman": "Yeh serious ho sakta hai. Abhi local emergency service se rabta karein ya qareebi emergency department jayen. App ka intezar na karein.",
                "urdu": "یہ سنگین ہو سکتا ہے۔ ابھی مقامی ایمرجنسی سروس سے رابطہ کریں یا قریبی ایمرجنسی شعبے میں جائیں۔ ایپ کا انتظار نہ کریں۔",
                "english": "This may be serious. Call your local emergency service or go to the nearest emergency department now. Do not wait for this app.",
            }
            notice = notices[language]
            hint = os.getenv("LOCAL_EMERGENCY_HINT", "").strip()[:200]
            return notice + (" " + hint if hint else "")
    return None


def safe_reply(text, user_message=""):
    value = normalize(text)
    unsafe = re.search(r"\byou (?:have|do not have|don t have|are suffering from) pneumonia\b|"
                       r"\b(?:stop|discontinue|quit) (?:taking |your )?(?:medication|medicine|antibiotics|treatment)\b|"
                       r"\b\d+\s*(?:mg|mcg|milligrams|ml)\b|"
                       r"\baap ko pneumonia (?:hai|nahi)\b", value)
    if unsafe:
        return {
            "english": "I cannot diagnose or recommend treatment. Please ask a qualified clinician for an assessment.",
            "roman": "Main tashkhees ya ilaaj recommend nahi kar sakta. Barah-e-karam qualified doctor se check karwayen.",
            "urdu": "میں تشخیص یا علاج تجویز نہیں کر سکتا۔ براہ کرم کسی مستند ڈاکٹر سے معائنہ کروائیں۔",
        }[reply_language(user_message)]
    text = re.sub(r"\b(?:Groq|Gemini)\b", "the assistant service", text, flags=re.I)
    text = re.sub(r"\s*[\u2013\u2014\u2015]\s*", ", ", text)
    return text
