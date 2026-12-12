"""
HireLoop — Single-file HR & Candidate Platform
---------------------------------------------
Merged from the supplied project: Streamlit UI, SQLite persistence,
resume parsing, TF-IDF matching, HR and candidate workflows.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""
import os, re, sqlite3, hashlib, secrets
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd

try:
    import pdfplumber
except ImportError:
    pdfplumber = None
try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None
try:
    import docx
except ImportError:
    docx = None
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = cosine_similarity = None

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "hireloop.db"
UPLOAD_DIR = BASE_DIR / "uploads" / "resumes"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf", "docx", "doc", "txt"}
SKILLS_DB = [
    "python","java","c++","c#","javascript","typescript","r","go","rust","php","ruby",
    "swift","kotlin","scala","matlab","sql","html","css","machine learning",
    "deep learning","data science","artificial intelligence","nlp",
    "natural language processing","computer vision","neural networks","scikit-learn",
    "sklearn","tensorflow","pytorch","keras","pandas","numpy","matplotlib","seaborn",
    "opencv","data analysis","data visualization","statistics","regression",
    "classification","clustering","xgboost","flask","django","streamlit","fastapi",
    "react","angular","vue","node.js","express","spring","spring boot",".net",
    "rest api","graphql","microservices","mysql","postgresql","mongodb","sqlite",
    "oracle","redis","cassandra","elasticsearch","firebase","aws","azure","gcp",
    "docker","kubernetes","jenkins","ci/cd","git","github","gitlab","linux",
    "terraform","ansible","project management","agile","scrum","communication",
    "leadership","team management","problem solving","excel","power bi","tableau",
    "jira","confluence"
]
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(\+\d{1,3}[-.\s]?)?\(?\d{2,5}\)?[-.\s]?\d{3,5}[-.\s]?\d{3,5}\b")
EXP_RE = re.compile(r"(\d+\.?\d*)\s*\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)?", re.I)

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c

def init_db():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, email TEXT UNIQUE NOT NULL,
          password_hash TEXT NOT NULL, role TEXT NOT NULL, company_name TEXT, created_at TEXT);
        CREATE TABLE IF NOT EXISTS jobs(
          id INTEGER PRIMARY KEY, hr_id INTEGER NOT NULL, title TEXT NOT NULL,
          description TEXT NOT NULL, required_skills TEXT, min_experience REAL DEFAULT 0,
          location TEXT, status TEXT DEFAULT 'open', created_at TEXT,
          FOREIGN KEY(hr_id) REFERENCES users(id));
        CREATE TABLE IF NOT EXISTS resumes(
          id INTEGER PRIMARY KEY, candidate_id INTEGER NOT NULL, file_path TEXT,
          original_filename TEXT, raw_text TEXT, parsed_name TEXT, parsed_email TEXT,
          parsed_phone TEXT, parsed_skills TEXT, parsed_experience_years REAL DEFAULT 0,
          parsed_education TEXT, uploaded_at TEXT,
          FOREIGN KEY(candidate_id) REFERENCES users(id));
        CREATE TABLE IF NOT EXISTS applications(
          id INTEGER PRIMARY KEY, job_id INTEGER NOT NULL, candidate_id INTEGER NOT NULL,
          resume_id INTEGER NOT NULL, match_score REAL DEFAULT 0, status TEXT DEFAULT 'applied',
          applied_at TEXT, UNIQUE(job_id,candidate_id),
          FOREIGN KEY(job_id) REFERENCES jobs(id), FOREIGN KEY(candidate_id) REFERENCES users(id),
          FOREIGN KEY(resume_id) REFERENCES resumes(id));
        CREATE TABLE IF NOT EXISTS messages(
          id INTEGER PRIMARY KEY, application_id INTEGER NOT NULL, sender_id INTEGER NOT NULL,
          message TEXT NOT NULL, sent_at TEXT,
          FOREIGN KEY(application_id) REFERENCES applications(id),
          FOREIGN KEY(sender_id) REFERENCES users(id));
        """)
init_db()

def query(sql, args=(), one=False):
    with conn() as c:
        cur = c.execute(sql, args)
        rows = cur.fetchall()
    if one:
        return dict(rows[0]) if rows else None
    return [dict(r) for r in rows]

def execute(sql, args=()):
    with conn() as c:
        cur = c.execute(sql, args)
        c.commit()
        return cur.lastrowid

def pw_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 240000).hex()
    return f"{salt}${digest}"

def check_pw(password, stored):
    try:
        salt, expected = stored.split("$", 1)
        return secrets.compare_digest(pw_hash(password, salt).split("$",1)[1], expected)
    except Exception:
        return False

def parse_resume(path):
    ext = Path(path).suffix.lower()
    text = ""
    if ext == ".pdf":
        if pdfplumber:
            try:
                with pdfplumber.open(path) as pdf:
                    text = "\n".join(p.extract_text() or "" for p in pdf.pages)
            except Exception:
                text = ""
        if not text and PdfReader:
            try:
                text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
            except Exception:
                pass
    elif ext in (".docx", ".doc"):
        if docx:
            try:
                d = docx.Document(path)
                text = "\n".join(p.text for p in d.paragraphs)
                text += "\n" + "\n".join(" ".join(cell.text for cell in row.cells)
                                         for table in d.tables for row in table.rows)
            except Exception:
                pass
    elif ext == ".txt":
        text = Path(path).read_text(errors="ignore")
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    name = "Not Detected"
    for line in lines[:8]:
        if (len(line.split()) <= 5 and len(line) > 2 and not any(ch.isdigit() for ch in line)
            and not EMAIL_RE.search(line) and not PHONE_RE.search(line)
            and line.lower() not in {"resume","cv","curriculum vitae","profile"}):
            name = line.title(); break
    email = EMAIL_RE.search(text)
    phone = PHONE_RE.search(text)
    skills = sorted({s for s in SKILLS_DB if re.search(
        r"(?<![a-zA-Z0-9])"+re.escape(s)+r"(?![a-zA-Z0-9])", text.lower())})
    exp = [float(x) for x in EXP_RE.findall(text) if x]
    edu_keys = ["b.tech","btech","b.e.","be","bachelor","m.tech","mtech","master",
                "msc","m.sc","bsc","b.sc","phd","ph.d","mba","bca","mca","diploma","12th","10th"]
    education = ", ".join(sorted({k.upper() if len(k)<=5 else k.title()
                                 for k in edu_keys if k in text.lower()})) or "Not Detected"
    return {"raw_text":text,"name":name,"email":email.group(0) if email else "Not Detected",
            "phone":phone.group(0).strip() if phone else "Not Detected",
            "skills":skills,"experience_years":max(exp) if exp else 0.0,"education":education}

def match_score(resume_text, skills, years, job):
    jobskills = [s.strip().lower() for s in (job.get("required_skills") or "").split(",") if s.strip()]
    candidate = {s.lower() for s in skills}
    skill_score = len(candidate.intersection(jobskills))/len(jobskills) if jobskills else 0
    required_exp = float(job.get("min_experience") or 0)
    exp_score = min(float(years or 0)/required_exp,1) if required_exp else 1
    job_text = (job.get("description","") + " " + " ".join(jobskills)).strip()
    text_score = 0
    if TfidfVectorizer and resume_text.strip() and job_text:
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1,2))
            matrix = vec.fit_transform([resume_text,job_text])
            text_score = float(cosine_similarity(matrix[0:1],matrix[1:2])[0][0])
        except Exception:
            text_score = 0
    score = (text_score*.5 + skill_score*.35 + exp_score*.15)*100
    return round(max(0,min(score,100)),2)

def get_applications_for_job(job_id):
    rows = query("""SELECT a.*,u.full_name,u.email,r.original_filename,r.parsed_skills,
                    r.parsed_experience_years,r.raw_text
                    FROM applications a JOIN users u ON u.id=a.candidate_id
                    JOIN resumes r ON r.id=a.resume_id WHERE a.job_id=?""",(job_id,))
    job = query("SELECT * FROM jobs WHERE id=?",(job_id,),one=True)
    for r in rows:
        r["match_score"] = match_score(r["raw_text"] or "", (r["parsed_skills"] or "").split(","),
                                      r["parsed_experience_years"],job)
    return sorted(rows,key=lambda x:x["match_score"],reverse=True)

st.set_page_config(page_title="HireLoop | HR & Candidate Platform",page_icon="🧭",layout="wide")
st.title("🧭 HireLoop")
st.caption("HR & Candidate Hiring Platform · Resume parsing · ML matching")
if "user" not in st.session_state: st.session_state.user=None

def register_ui():
    st.subheader("Create account")
    role = st.radio("I am registering as",["candidate","hr"],format_func=lambda x:
                    "🎓 Candidate (job seeker)" if x=="candidate" else "🏢 HR / Recruiter",horizontal=True)
    with st.form("register"):
        name=st.text_input("Full name")
        email=st.text_input("Email")
        company=st.text_input("Company name") if role=="hr" else ""
        password=st.text_input("Password",type="password")
        confirm=st.text_input("Confirm password",type="password")
        submit=st.form_submit_button("Create account",type="primary")
    if submit:
        if not name.strip() or not EMAIL_RE.fullmatch(email.strip()) or len(password)<6 or not re.search(r"[A-Za-z]",password) or not re.search(r"\d",password):
            st.error("Enter a name, valid email, and password with at least 6 characters including letters and numbers.")
        elif password!=confirm: st.error("Passwords do not match.")
        elif role=="hr" and not company.strip(): st.error("Company name is required for HR accounts.")
        else:
            try:
                execute("INSERT INTO users(full_name,email,password_hash,role,company_name,created_at) VALUES(?,?,?,?,?,?)",
                        (name.strip(),email.strip().lower(),pw_hash(password),role,company.strip() or None,now()))
                st.success("Account created. Switch to Log in.")
            except sqlite3.IntegrityError: st.error("An account with this email already exists.")

def auth_screen():
    left,right=st.columns([1,1])
    with left:
        tab1,tab2=st.tabs(["Log in","Register"])
        with tab1:
            with st.form("login"):
                email=st.text_input("Email",key="login_email")
                password=st.text_input("Password",type="password",key="login_password")
                submit=st.form_submit_button("Log in",type="primary",use_container_width=True)
            if submit:
                user=query("SELECT * FROM users WHERE email=?",(email.strip().lower(),),one=True)
                if user and check_pw(password,user["password_hash"]):
                    user.pop("password_hash",None); st.session_state.user=user; st.rerun()
                else: st.error("Invalid email or password.")
        with tab2: register_ui()
    with right:
        st.markdown("### How HireLoop works")
        st.info("**Candidates:** upload a resume, extract skills, browse roles and apply.")
        st.info("**HR teams:** post roles, review applicants ranked by TF-IDF/skill/experience match, and update application status.")

if st.session_state.user is None:
    auth_screen()
    st.stop()

user=st.session_state.user
with st.sidebar:
    st.markdown(f"### 👋 {user['full_name']}")
    st.caption("HR / Recruiter" if user["role"]=="hr" else "Candidate")
    if user.get("company_name"): st.caption(user["company_name"])
    page=st.radio("Navigation",["Home","Post a Job","Manage Applicants","HR Dashboard"] if user["role"]=="hr"
                   else ["Home","My Resumes","Browse Jobs","My Applications"])
    if st.button("Log out"):
        st.session_state.user=None; st.rerun()

if page=="Home":
    if user["role"]=="hr":
        jobs=query("SELECT * FROM jobs WHERE hr_id=?",(user["id"],))
        apps=query("SELECT COUNT(*) n FROM applications a JOIN jobs j ON j.id=a.job_id WHERE j.hr_id=?",(user["id"],),one=True)["n"]
        c1,c2,c3=st.columns(3); c1.metric("Jobs posted",len(jobs)); c2.metric("Open positions",sum(j["status"]=="open" for j in jobs)); c3.metric("Applications",apps)
        st.write("Use the sidebar to post jobs, manage applicants, and view recruitment analytics.")
    else:
        c1,c2=st.columns(2)
        c1.metric("Resumes uploaded",query("SELECT COUNT(*) n FROM resumes WHERE candidate_id=?",(user["id"],),one=True)["n"])
        c2.metric("Jobs applied to",query("SELECT COUNT(*) n FROM applications WHERE candidate_id=?",(user["id"],),one=True)["n"])
        st.write("Upload your resume, browse open jobs, and track your applications.")

elif page=="Post a Job":
    st.subheader("📝 Post a new job")
    with st.form("post_job"):
        title=st.text_input("Job title *")
        description=st.text_area("Job description *",height=170)
        skills=st.text_input("Required skills (comma-separated) *")
        col1,col2=st.columns(2)
        experience=col1.number_input("Minimum experience (years)",min_value=0.0,max_value=50.0,step=0.5)
        location=col2.text_input("Location")
        submitted=st.form_submit_button("Post job",type="primary")
    if submitted:
        if not title.strip() or not description.strip() or not skills.strip(): st.error("Fill in the required fields.")
        else:
            execute("INSERT INTO jobs(hr_id,title,description,required_skills,min_experience,location,created_at) VALUES(?,?,?,?,?,?,?)",
                    (user["id"],title.strip(),description.strip(),",".join(s.strip() for s in skills.split(",") if s.strip()),experience,location.strip(),now()))
            st.success("Job posted successfully.")

elif page=="My Resumes":
    st.subheader("📄 My resumes")
    uploaded=st.file_uploader("Upload resume (PDF, DOCX, DOC, TXT; max 10 MB)",type=["pdf","docx","doc","txt"])
    if uploaded and st.button("Upload & parse resume",type="primary"):
        if uploaded.size>10*1024*1024: st.error("File is larger than 10 MB.")
        else:
            safe=re.sub(r"[^A-Za-z0-9_.-]","_",uploaded.name)
            target=UPLOAD_DIR/f"{user['id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe}"
            target.write_bytes(uploaded.getvalue())
            try:
                parsed=parse_resume(str(target))
                execute("""INSERT INTO resumes(candidate_id,file_path,original_filename,raw_text,parsed_name,
                        parsed_email,parsed_phone,parsed_skills,parsed_experience_years,parsed_education,uploaded_at)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (user["id"],str(target),uploaded.name,parsed["raw_text"],parsed["name"],parsed["email"],
                         parsed["phone"],",".join(parsed["skills"]),parsed["experience_years"],parsed["education"],now()))
                st.success("Resume uploaded and parsed.")
                st.json({k:v for k,v in parsed.items() if k!="raw_text"})
            except Exception as e:
                target.unlink(missing_ok=True); st.error(f"Resume parsing failed: {e}")
    resumes=query("SELECT * FROM resumes WHERE candidate_id=? ORDER BY uploaded_at DESC",(user["id"],))
    for r in resumes:
        with st.expander(f"{r['original_filename']} · uploaded {r['uploaded_at']}"):
            st.write("Name:",r["parsed_name"]," | Email:",r["parsed_email"])
            st.write("Skills:",r["parsed_skills"] or "Not detected")
            st.write("Experience:",r["parsed_experience_years"],"years · Education:",r["parsed_education"])

elif page=="Browse Jobs":
    st.subheader("🔍 Browse open jobs")
    resumes=query("SELECT id,original_filename FROM resumes WHERE candidate_id=? ORDER BY uploaded_at DESC",(user["id"],))
    applied={x["job_id"] for x in query("SELECT job_id FROM applications WHERE candidate_id=?",(user["id"],))}
    search=st.text_input("Search by title, skill, or location")
    jobs=query("SELECT j.*,u.company_name FROM jobs j JOIN users u ON u.id=j.hr_id WHERE j.status='open' ORDER BY j.created_at DESC")
    jobs=[j for j in jobs if not search or search.lower() in (j["title"]+" "+j["description"]+" "+j["required_skills"]+" "+(j["location"] or "")).lower()]
    if not resumes: st.warning("Upload a resume in My Resumes before applying.")
    if not jobs: st.info("No matching open jobs.")
    for j in jobs:
        with st.container(border=True):
            st.markdown(f"### {j['title']}")
            st.caption(f"{j['company_name'] or 'Company'} · {j['location'] or 'Location not specified'} · {j['min_experience']}+ years")
            st.write(j["description"])
            st.write("**Required skills:**",j["required_skills"])
            if j["id"] in applied: st.success("Already applied")
            elif resumes:
                chosen=st.selectbox("Choose resume",resumes,format_func=lambda r:r["original_filename"],key=f"resume_{j['id']}")
                if st.button("Apply",key=f"apply_{j['id']}",type="primary"):
                    resume=query("SELECT * FROM resumes WHERE id=? AND candidate_id=?",(chosen["id"],user["id"]),one=True)
                    score=match_score(resume["raw_text"] or "",(resume["parsed_skills"] or "").split(","),resume["parsed_experience_years"],j)
                    try:
                        execute("INSERT INTO applications(job_id,candidate_id,resume_id,match_score,status,applied_at) VALUES(?,?,?,?,?,?)",
                                (j["id"],user["id"],chosen["id"],score,"applied",now()))
                        st.success(f"Applied successfully · match score {score}%")
                    except sqlite3.IntegrityError: st.warning("You already applied.")

elif page=="Manage Applicants":
    st.subheader("📋 Manage applicants")
    jobs=query("SELECT * FROM jobs WHERE hr_id=? ORDER BY created_at DESC",(user["id"],))
    if not jobs: st.info("Post a job first.")
    else:
        job=st.selectbox("Select job",jobs,format_func=lambda j:f"{j['title']} (#{j['id']} · {j['status']})")
        col1,col2=st.columns(2)
        if col1.button("Close job" if job["status"]=="open" else "Reopen job"):
            execute("UPDATE jobs SET status=? WHERE id=?",("closed" if job["status"]=="open" else "open",job["id"])); st.rerun()
        ranked=get_applications_for_job(job["id"])
        if not ranked: st.info("No applicants yet.")
        for a in ranked:
            with st.container(border=True):
                st.markdown(f"### {a['full_name']} · {a['match_score']}% match")
                st.caption(f"{a['email']} · {a['original_filename']} · {a['parsed_experience_years']} years")
                st.write("Skills:",a["parsed_skills"] or "Not detected")
                status=st.selectbox("Application status",["applied","shortlisted","rejected","hired"],
                                    index=["applied","shortlisted","rejected","hired"].index(a["status"]),
                                    key=f"status_{a['id']}")
                if st.button("Save status",key=f"save_{a['id']}"):
                    execute("UPDATE applications SET status=? WHERE id=?",(status,a["id"])); st.success("Status updated.")
                msgs=query("""SELECT m.*,u.full_name FROM messages m JOIN users u ON u.id=m.sender_id
                              WHERE m.application_id=? ORDER BY m.sent_at""",(a["id"],))
                for m in msgs: st.caption(f"{m['full_name']} · {m['sent_at']}: {m['message']}")
                with st.form(f"message_{a['id']}"):
                    message=st.text_input("Send message to candidate")
                    if st.form_submit_button("Send message") and message.strip():
                        execute("INSERT INTO messages(application_id,sender_id,message,sent_at) VALUES(?,?,?,?)",
                                (a["id"],user["id"],message.strip(),now())); st.success("Message sent.")

elif page=="HR Dashboard":
    st.subheader("📊 HR analytics")
    jobs=query("SELECT * FROM jobs WHERE hr_id=?",(user["id"],))
    apps=query("""SELECT a.status,j.title,a.match_score FROM applications a JOIN jobs j ON j.id=a.job_id
                  WHERE j.hr_id=?""",(user["id"],))
    c1,c2,c3=st.columns(3); c1.metric("Total jobs",len(jobs)); c2.metric("Open jobs",sum(j["status"]=="open" for j in jobs)); c3.metric("Applications",len(apps))
    if jobs:
        job_df=pd.DataFrame([{"Job":j["title"],"Applicants":sum(a["title"]==j["title"] for a in apps)} for j in jobs])
        st.bar_chart(job_df.set_index("Job"))
    if apps:
        st.write("Application status")
        st.bar_chart(pd.Series([a["status"] for a in apps]).value_counts())
        st.write("Recent applications")
        st.dataframe(pd.DataFrame(apps),use_container_width=True)

elif page=="My Applications":
    st.subheader("📨 My applications")
    apps=query("""SELECT a.*,j.title,j.location,j.hr_id,u.company_name FROM applications a
                  JOIN jobs j ON j.id=a.job_id JOIN users u ON u.id=j.hr_id
                  WHERE a.candidate_id=? ORDER BY a.applied_at DESC""",(user["id"],))
    if not apps: st.info("You have not applied to any jobs yet.")
    for a in apps:
        with st.container(border=True):
            st.markdown(f"### {a['title']} · {a['company_name'] or 'Company'}")
            st.caption(f"{a['location'] or 'Location not specified'} · Applied {a['applied_at']}")
            st.write(f"Status: **{a['status']}** · Match score: **{a['match_score']}%**")
            msgs=query("""SELECT m.*,u.full_name FROM messages m JOIN users u ON u.id=m.sender_id
                          WHERE m.application_id=? ORDER BY m.sent_at""",(a["id"],))
            for m in msgs: st.info(f"{m['full_name']} · {m['sent_at']}: {m['message']}")
            with st.form(f"candidate_msg_{a['id']}"):
                message=st.text_input("Reply to HR")
                if st.form_submit_button("Send reply") and message.strip():
                    execute("INSERT INTO messages(application_id,sender_id,message,sent_at) VALUES(?,?,?,?)",
                            (a["id"],user["id"],message.strip(),now())); st.success("Message sent.")
