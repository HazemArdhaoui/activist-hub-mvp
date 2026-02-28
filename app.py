import streamlit as st
import numpy as np
import pandas as pd
import time
import uuid
from datetime import datetime
from sentence_transformers import SentenceTransformer, util

# ==========================================
# 1. PAGE CONFIGURATION & TRANSLATIONS
# ==========================================
st.set_page_config(
    page_title="Activist Hub | We Love Sousse",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed" # We won't use the sidebar anymore to prevent hiding!
)

TRANSLATIONS = {
    "en": {
        "nav_volunteer": "👨‍💻 Volunteer Dashboard",
        "nav_admin": "⚙️ Admin Dashboard",
        "lang_selector": "🌐 Language",
        "admin_title": "⚙️ NGO Admin Dashboard",
        "admin_subtitle": "Manage missions, verify impact, and view analytics.",
        "kpi_missions": "Total Missions",
        "kpi_hours": "Verified Hours",
        "kpi_vols": "Total Volunteers",
        "tab_verify": "✅ Verifications",
        "tab_missions": "📋 Manage Missions",
        "tab_analytics": "📊 Impact Analytics",
        "pending_verifications": "🛡️ Pending Verifications",
        "no_pending": "No pending submissions. The queue is clean.",
        "verify_btn": "✅ Verify",
        "reject_btn": "❌ Reject",
        "verified_hours_label": "Enter Verified Hours (Admin only):",
        "report_label": "Volunteer Report:",
        "add_mission": "➕ Add Mission",
        "m_title": "Mission Title",
        "m_desc": "Description",
        "m_skills": "Required Skills (comma separated)",
        "m_impact": "Impact Level",
        "publish_btn": "Publish Mission",
        "active_missions": "📋 Active Missions",
        "delete_btn": "🗑️ Delete",
        "analytics_title": "📊 Platform Impact Analytics",
        "tab_matcher": "🎯 Find Missions",
        "tab_identity": "🏆 My Profile & Badges",
        "hub_title": "🤝 AI Mission Matcher",
        "hub_subtitle": "Describe your skills and availability. Our AI will find the perfect civic opportunity for you.",
        "profile_label": "What are you passionate about?",
        "profile_placeholder": "e.g. I am good at public speaking and want to help the environment...",
        "ai_match_btn": "🧠 Generate AI Matches",
        "smart_matches": "🎯 Smart Matches Found",
        "adjust_profile": "← Adjust Profile",
        "match_rate": "AI MATCH RATE",
        "join_btn": "🚀 Join Mission",
        "logging_impact": "Logging Impact:",
        "mission_briefing": "Mission Briefing",
        "submit_impact": "Submit Completion Request",
        "submit_desc": "Describe what you did. The Admin will review your report, assign your verified hours, and issue your badge.",
        "submit_placeholder": "I helped clean 3km of the beach and collected 10 bags of plastic...",
        "submit_btn": "📤 Submit Request",
        "pending_status": "⏳ Verification Pending",
        "pending_msg": "Your report is waiting for NGO approval. Check your Profile tab later for your badge!",
        "return_hub": "Find Another Mission",
        "my_portfolio": "👤 My Impact Portfolio",
        "pts": "Points",
        "reliability": "Reliability",
        "current_tier": "Current Tier:",
        "verified_certs": "🛡️ Verified Impact Certificates",
        "no_certs": "Complete missions and await admin verification to unlock your Civic Certificates.",
        "acquired_skills": "Acquired Skills:",
        "cv_snippet": "📄 Ready-to-Use CV Snippet:",
        "top_contributors": "🏆 Top Contributors",
        "achievements": "🎯 Achievements"
    },
    "fr": {
        "nav_volunteer": "👨‍💻 Espace Volontaire",
        "nav_admin": "⚙️ Tableau de Bord Admin",
        "lang_selector": "🌐 Langue",
        "admin_title": "⚙️ Administration ONG",
        "admin_subtitle": "Gérez les missions, vérifiez l'impact et consultez les analyses.",
        "kpi_missions": "Missions Totales",
        "kpi_hours": "Heures Vérifiées",
        "kpi_vols": "Volontaires",
        "tab_verify": "✅ Vérifications",
        "tab_missions": "📋 Gérer les Missions",
        "tab_analytics": "📊 Analyses d'Impact",
        "pending_verifications": "🛡️ Vérifications en attente",
        "no_pending": "Aucune soumission en attente.",
        "verify_btn": "✅ Vérifier",
        "reject_btn": "❌ Rejeter",
        "verified_hours_label": "Saisir les heures réelles (Admin) :",
        "report_label": "Rapport du volontaire :",
        "add_mission": "➕ Ajouter une Mission",
        "m_title": "Titre de la mission",
        "m_desc": "Description",
        "m_skills": "Compétences (séparées par des virgules)",
        "m_impact": "Niveau d'Impact",
        "publish_btn": "Publier la Mission",
        "active_missions": "📋 Missions Actives",
        "delete_btn": "🗑️ Supprimer",
        "analytics_title": "📊 Analyses de la Plateforme",
        "tab_matcher": "🎯 Trouver des Missions",
        "tab_identity": "🏆 Mon Profil et Badges",
        "hub_title": "🤝 Matcher de Missions IA",
        "hub_subtitle": "Décrivez vos compétences. Notre IA trouvera l'opportunité parfaite pour vous.",
        "profile_label": "Quelles sont vos passions ?",
        "profile_placeholder": "ex. J'aime parler en public et protéger l'environnement...",
        "ai_match_btn": "🧠 Trouver des Missions",
        "smart_matches": "🎯 Correspondances Trouvées",
        "adjust_profile": "← Modifier le Profil",
        "match_rate": "TAUX DE CORRESPONDANCE",
        "join_btn": "🚀 Rejoindre la Mission",
        "logging_impact": "Enregistrement de l'impact :",
        "mission_briefing": "Détails de la Mission",
        "submit_impact": "Soumettre la réalisation",
        "submit_desc": "Décrivez ce que vous avez fait. L'Admin validera vos heures et votre badge.",
        "submit_placeholder": "J'ai aidé à nettoyer 3km de plage...",
        "submit_btn": "📤 Soumettre",
        "pending_status": "⏳ Vérification en attente",
        "pending_msg": "Votre rapport est en attente d'approbation. Consultez votre profil plus tard !",
        "return_hub": "Chercher une autre mission",
        "my_portfolio": "👤 Mon Portfolio",
        "pts": "Points",
        "reliability": "Fiabilité",
        "current_tier": "Niveau Actuel :",
        "verified_certs": "🛡️ Certificats d'Impact",
        "no_certs": "Terminez des missions et attendez la vérification pour débloquer vos certificats.",
        "acquired_skills": "Compétences acquises :",
        "cv_snippet": "📄 Extrait CV professionnel :",
        "top_contributors": "🏆 Meilleurs Contributeurs",
        "achievements": "🎯 Succès"
    },
    "ar": {
        "nav_volunteer": "👨‍💻 فضاء المتطوعين",
        "nav_admin": "⚙️ لوحة الإدارة",
        "lang_selector": "🌐 اللغة",
        "admin_title": "⚙️ لوحة إدارة المنظمة",
        "admin_subtitle": "إدارة المهام، التحقق من التأثير، وعرض الإحصائيات.",
        "kpi_missions": "إجمالي المهام",
        "kpi_hours": "الساعات المعتمدة",
        "kpi_vols": "المتطوعين",
        "tab_verify": "✅ التحققات",
        "tab_missions": "📋 إدارة المهام",
        "tab_analytics": "📊 إحصائيات التأثير",
        "pending_verifications": "🛡️ تحققات قيد الانتظار",
        "no_pending": "لا توجد طلبات قيد الانتظار.",
        "verify_btn": "✅ اعتماد",
        "reject_btn": "❌ رفض",
        "verified_hours_label": "أدخل الساعات الفعلية (للمسؤول):",
        "report_label": "تقرير المتطوع:",
        "add_mission": "➕ إضافة مهمة",
        "m_title": "عنوان المهمة",
        "m_desc": "الوصف",
        "m_skills": "المهارات (مفصولة بفاصلة)",
        "m_impact": "مستوى التأثير",
        "publish_btn": "نشر المهمة",
        "active_missions": "📋 المهام النشطة",
        "delete_btn": "🗑️ حذف",
        "analytics_title": "📊 إحصائيات المنصة",
        "tab_matcher": "🎯 البحث عن مهام",
        "tab_identity": "🏆 ملفي والشارات",
        "hub_title": "🤝 المطابقة الذكية للمهام",
        "hub_subtitle": "صِف مهاراتك واهتماماتك. سيقوم الذكاء الاصطناعي بإيجاد المهمة المثالية لك.",
        "profile_label": "ما هي اهتماماتك؟",
        "profile_placeholder": "مثال: أجيد التحدث أمام الجمهور...",
        "ai_match_btn": "🧠 البحث بالذكاء الاصطناعي",
        "smart_matches": "🎯 المهام المطابقة",
        "adjust_profile": "← تعديل الملف",
        "match_rate": "نسبة المطابقة",
        "join_btn": "🚀 انضم للمهمة",
        "logging_impact": "تسجيل التأثير:",
        "mission_briefing": "تفاصيل المهمة",
        "submit_impact": "تقديم طلب الإنجاز",
        "submit_desc": "صِف ما قمت به. سيقوم المسؤول بمراجعة التقرير واعتماد ساعاتك الموثقة.",
        "submit_placeholder": "قمت بتنظيف 3 كيلومترات من الشاطئ...",
        "submit_btn": "📤 إرسال الطلب",
        "pending_status": "⏳ قيد المراجعة",
        "pending_msg": "تقريرك في انتظار موافقة المنظمة. راجع ملفك الشخصي لاحقًا!",
        "return_hub": "البحث عن مهمة أخرى",
        "my_portfolio": "👤 ملف التأثير الخاص بي",
        "pts": "نقاط",
        "reliability": "الموثوقية",
        "current_tier": "المستوى الحالي:",
        "verified_certs": "🛡️ شهادات التأثير المعتمدة",
        "no_certs": "أكمل المهام وانتظر التحقق لفتح شهاداتك.",
        "acquired_skills": "المهارات المكتسبة:",
        "cv_snippet": "📄 فقرة جاهزة للسيرة الذاتية:",
        "top_contributors": "🏆 أفضل المساهمين",
        "achievements": "🎯 الإنجازات"
    }
}

if 'lang' not in st.session_state: st.session_state.lang = 'en'
def t(key): return TRANSLATIONS[st.session_state.lang].get(key, key)

# ==========================================
# 2. CUSTOM SAAS CSS (Forced White Inputs)
# ==========================================
def inject_custom_css():
    rtl_css = ""
    if st.session_state.lang == 'ar':
        rtl_css = """
        .stApp { direction: rtl; text-align: right; }
        .cert-cv-block, .saas-card { text-align: right; }
        div.stButton > button { text-align: center; }
        """
        
    st.markdown(f"""
<style>
:root {{ --primary: #0A192F; --accent: #4FD1C5; --bg: #F8FAFC; --text: #334155; --card: #FFFFFF; }}
.stApp {{ background-color: var(--bg); font-family: 'Inter', sans-serif; }}
#MainMenu {{visibility: hidden;}} footer {{visibility: hidden;}} header {{visibility: hidden;}}
h1, h2, h3, h4 {{ color: var(--primary) !important; font-weight: 800 !important; letter-spacing: -0.5px; }}
p, span {{ color: var(--text); }}

/* Force Inputs to be light theme even if OS is dark mode */
.stTextArea textarea, .stTextInput input, .stNumberInput input {{
    background-color: #FFFFFF !important;
    color: #0A192F !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}}
.stTextArea textarea:focus, .stTextInput input:focus {{ border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important; }}

/* Top Navigation Radio Buttons */
div[role="radiogroup"] {{ justify-content: center; background: #FFFFFF; padding: 10px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); border: 1px solid #E2E8F0; margin-bottom: 20px; }}
label[data-baseweb="radio"] {{ padding: 10px 20px !important; }}

div.stButton > button {{
    background-color: var(--primary); color: white !important; border-radius: 8px;
    padding: 0.6rem 1.2rem; font-weight: 700; border: none; width: 100%; transition: all 0.2s ease;
}}
div.stButton > button:hover {{ background-color: var(--accent); color: var(--primary) !important; transform: translateY(-2px); box-shadow: 0 4px 12px rgba(79, 209, 197, 0.4); }}

.saas-card {{
    background-color: var(--card); padding: 24px; border-radius: 16px; box-shadow: 0 4px 20px rgba(0,0,0,0.04);
    border: 1px solid #E2E8F0; margin-bottom: 20px; transition: transform 0.2s ease; height: 100%; display: flex; flex-direction: column;
}}
.saas-card:hover {{ transform: translateY(-3px); box-shadow: 0 8px 30px rgba(0,0,0,0.08); border-color: #CBD5E1; }}

.kpi-card {{ text-align: center; border-top: 4px solid var(--accent); }}
.kpi-card h3 {{ font-size: 32px; margin: 0; color: var(--primary) !important; }}
.kpi-card p {{ font-size: 11px; text-transform: uppercase; font-weight: 800; color: #64748B; margin: 5px 0 0 0; }}
.skill-tag {{ background: #F0F9FF; color: #0284C7; padding: 6px 14px; border-radius: 20px; font-size: 11px; font-weight: 700; margin-right: 6px; display: inline-block; margin-bottom: 6px; border: 1px solid #BAE6FD; }}
.badge-status {{ padding: 4px 12px; border-radius: 20px; font-size: 11px; font-weight: 800; text-transform: uppercase; display: inline-block; }}
.status-pending {{ background: #FEF3C7; color: #D97706; border: 1px solid #FDE68A; }}

.verified-cert {{
    background: linear-gradient(135deg, #0A192F 0%, #1e293b 100%); padding: 30px; border-radius: 16px;
    color: white; border-left: 8px solid var(--accent); position: relative; overflow: hidden; margin-bottom: 20px; box-shadow: 0 10px 25px rgba(10,25,47,0.2);
}}
.cert-cv-block {{ background: rgba(255,255,255,0.05); padding: 15px; border-radius: 8px; margin-top: 15px; border: 1px solid rgba(255,255,255,0.1); font-size: 13px; font-style: italic; color: #E2E8F0; line-height: 1.5; }}
.top-contributor {{ background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 100%); padding: 25px; border-radius: 16px; box-shadow: 0 0 20px rgba(79, 209, 197, 0.2); border: 2px solid var(--accent); text-align: center; }}
.leaderboard-row {{ display: flex; justify-content: space-between; align-items: center; background: #FFFFFF; padding: 12px 20px; border-radius: 12px; margin-bottom: 10px; border: 1px solid #F1F5F9; transition: transform 0.2s; }}
.rank-badge {{ background: var(--primary); color: white; width: 30px; height: 30px; display: flex; align-items: center; justify-content: center; border-radius: 50%; font-weight: bold; font-size: 14px; }}
{rtl_css}
</style>
    """, unsafe_allow_html=True)

# ==========================================
# 3. STATE MANAGEMENT & PRE-FILLED DB
# ==========================================
def init_state():
    if 'missions' not in st.session_state:
        st.session_state.missions =[
            {"id": "m1", "title": "Boujaafar Beach Cleaning", "desc": "Join our team to clean Sousse's main beach.", "skills":["Environment", "Teamwork"], "impact": "High"},
            {"id": "m2", "title": "Medina Tree Planting", "desc": "Plant 100 new trees around the historic Medina borders.", "skills":["Agriculture", "Environment"], "impact": "High"},
            {"id": "m3", "title": "Digital Awareness Campaign", "desc": "Create social media graphics to promote water conservation.", "skills":["Design", "Social Media"], "impact": "Low"},
            {"id": "m4", "title": "Ramadan Charity Logistics", "desc": "Organize and distribute food boxes to families in need.", "skills":["Organization", "Empathy"], "impact": "High"},
            {"id": "m5", "title": "School Tutoring Support", "desc": "Provide after-school math tutoring to underprivileged children.", "skills":["Education", "Communication"], "impact": "Medium"},
            {"id": "m6", "title": "Elderly Care Visits", "desc": "Spend time reading and talking with residents at the senior home.", "skills":["Empathy", "Listening"], "impact": "High"},
            {"id": "m7", "title": "Sousse Cultural Festival", "desc": "Assist with stage setup and guest management at the festival.", "skills":["Event Management", "Teamwork"], "impact": "Medium"},
            {"id": "m8", "title": "Neighborhood Recycling Drive", "desc": "Educate locals on sorting waste and collect recyclables.", "skills":["Environment", "Communication"], "impact": "Medium"},
            {"id": "m9", "title": "City Blood Donation Drive", "desc": "Register donors and provide refreshments at the hospital.", "skills":["Healthcare Support", "Organization"], "impact": "High"},
            {"id": "m10", "title": "Community Health Seminar", "desc": "Flyer distribution for diabetes awareness public seminar.", "skills":["Public Speaking", "Outreach"], "impact": "Low"}
        ]
    
    if 'users' not in st.session_state:
        st.session_state.users =[
            {"id": "u1", "name": "Youssef B.", "hours": 120, "points": 240, "trust": 98, "missions": 12, "is_me": False},
            {"id": "u2", "name": "Amira T.", "hours": 95, "points": 180, "trust": 95, "missions": 8, "is_me": False},
            {"id": "u3", "name": "Mehdi S.", "hours": 60, "points": 110, "trust": 88, "missions": 5, "is_me": False},
            {"id": "u4", "name": "Fatma K.", "hours": 45, "points": 80, "trust": 92, "missions": 4, "is_me": False},
            {"id": "u_me", "name": "Active Volunteer", "hours": 0, "points": 0, "trust": 100, "missions": 0, "is_me": True}
        ]
    
    if 'submissions' not in st.session_state: st.session_state.submissions =[]
    if 'total_hours_platform' not in st.session_state: st.session_state.total_hours_platform = 320
    if 'vol_step' not in st.session_state: st.session_state.vol_step = 1
    if 'matched_missions' not in st.session_state: st.session_state.matched_missions =[]
    if 'selected_mission' not in st.session_state: st.session_state.selected_mission = None

# ==========================================
# 4. AI & GAMIFICATION ENGINE
# ==========================================
@st.cache_resource(show_spinner=False)
def load_ai():
    return SentenceTransformer('all-MiniLM-L6-v2')

def get_smart_matches(profile_text, top_k=3):
    model = load_ai()
    docs =[f"{m['title']} {m['desc']} {' '.join(m['skills'])}" for m in st.session_state.missions]
    if not docs: return[]
    mission_embs = model.encode(docs, convert_to_tensor=True)
    user_emb = model.encode(profile_text, convert_to_tensor=True)
    scores = util.cos_sim(user_emb, mission_embs)[0]
    
    results =[]
    for i, m in enumerate(st.session_state.missions):
        results.append((m, min(int((float(scores[i]) * 100) + 20), 99)))
    return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

def calculate_points(hours, impact_level):
    multipliers = {"Low": 1.0, "Medium": 1.5, "High": 2.0}
    return int(hours * multipliers.get(impact_level, 1.0))

def get_level(pts):
    if pts >= 200: return "Platinum", "#8B5CF6", "💎"
    if pts >= 100: return "Gold", "#F59E0B", "🥇"
    if pts >= 50: return "Silver", "#94A3B8", "🥈"
    return "Bronze", "#D97706", "🥉"

# ==========================================
# 5. DASHBOARD 1: VOLUNTEER (Tabs: Matcher & Identity)
# ==========================================
def render_volunteer_dashboard():
    # Auto-reset if verified while waiting
    pending =[s for s in st.session_state.submissions if s['user_id'] == 'u_me' and s['status'] == 'pending']
    if not pending and st.session_state.vol_step == 4:
        st.session_state.vol_step = 1

    tabs = st.tabs([t('tab_matcher'), t('tab_identity')])
    
    # --- VOLUNTEER TAB 1: AI MATCHER ---
    with tabs[0]:
        if st.session_state.vol_step == 1:
            st.markdown(f"<h3>{t('hub_title')}</h3><p>{t('hub_subtitle')}</p>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                profile = st.text_area(t('profile_label'), placeholder=t('profile_placeholder'), height=120)
                if st.button(t('ai_match_btn'), use_container_width=True):
                    if profile.strip():
                        with st.spinner("Analyzing..."):
                            st.session_state.matched_missions = get_smart_matches(profile)
                            st.session_state.vol_step = 2
                            st.rerun()

        elif st.session_state.vol_step == 2:
            st.markdown(f"<h3>{t('smart_matches')}</h3>", unsafe_allow_html=True)
            if st.button(t('adjust_profile')): st.session_state.vol_step = 1; st.rerun()
            st.write("---")
            cols = st.columns(3)
            for idx, (mission, score) in enumerate(st.session_state.matched_missions):
                with cols[idx]:
                    skills_html = "".join([f"<span class='skill-tag'>{s}</span>" for s in mission['skills']])
                    st.markdown(f"""
<div class="saas-card"><h4 style="margin-top:0;">{mission['title']}</h4>
<p style="font-size: 13px; flex-grow: 1;">{mission['desc']}</p><div style="margin-bottom: 15px;">{skills_html}</div>
<div><div style="display: flex; justify-content: space-between; font-size: 11px; font-weight: 800; color: var(--primary);">
<span>{t('match_rate')}</span><span>{score}%</span></div>
<div style="background: #E2E8F0; border-radius: 10px; height: 6px; width: 100%; margin-top: 5px;">
<div style="background: var(--accent); border-radius: 10px; height: 100%; width: {score}%;"></div></div></div></div>
                    """, unsafe_allow_html=True)
                    if st.button(t('join_btn'), key=f"apply_{mission['id']}"):
                        st.session_state.selected_mission = mission
                        st.session_state.vol_step = 3
                        st.rerun()

        elif st.session_state.vol_step == 3:
            m = st.session_state.selected_mission
            st.markdown(f"<h3>{t('logging_impact')} <span style='color: var(--accent);'>{m['title']}</span></h3>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'<div class="saas-card"><h4 style="margin-top:0;">{t("mission_briefing")}</h4><p>{m["desc"]}</p></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="saas-card" style="margin-bottom:0px;"><h4 style="margin-top:0;">{t("submit_impact")}</h4><p style="font-size:13px;">{t("submit_desc")}</p></div>', unsafe_allow_html=True)
                report = st.text_area("Report", placeholder=t('submit_placeholder'), label_visibility="collapsed")
                if st.button(t('submit_btn')):
                    if report.strip():
                        st.session_state.submissions.append({
                            "id": str(uuid.uuid4()), "user_id": "u_me", "mission": m, 
                            "report": report, "status": "pending", "hours": 0, "date": datetime.today().strftime('%Y-%m-%d')
                        })
                        st.session_state.vol_step = 4
                        st.rerun()

        elif st.session_state.vol_step == 4:
            st.markdown(f"<div style='text-align:center; padding: 40px;'><h1 style='font-size: 50px;'>⏳</h1><h3>{t('pending_status')}</h3><p>{t('pending_msg')}</p></div>", unsafe_allow_html=True)
            _, cb, _ = st.columns([1,1,1])
            if cb.button(t('return_hub'), use_container_width=True):
                st.session_state.vol_step = 1; st.rerun()

    # --- VOLUNTEER TAB 2: CIVIC IDENTITY & LEADERBOARD ---
    with tabs[1]:
        me = next(u for u in st.session_state.users if u['is_me'])
        lvl_name, lvl_color, lvl_icon = get_level(me['points'])
        ranked_users = sorted(st.session_state.users, key=lambda x: x['points'], reverse=True)
        top_user = ranked_users[0]
        
        col_l, col_r = st.columns([1.5, 1])
        with col_l:
            st.markdown(f"<h3>{t('my_portfolio')}</h3>", unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(f'<div class="saas-card kpi-card"><h3>{me["points"]}</h3><p>{t("pts")}</p></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="saas-card kpi-card"><h3>{me["hours"]}</h3><p>{t("kpi_hours")}</p></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="saas-card kpi-card"><h3>{me["trust"]}%</h3><p>{t("reliability")}</p></div>', unsafe_allow_html=True)
            c4.markdown(f'<div class="saas-card kpi-card"><h3>{me["missions"]}</h3><p>Missions</p></div>', unsafe_allow_html=True)
            
            st.markdown(f"<div style='margin-bottom:20px; padding:15px; background:{lvl_color}20; border-left: 5px solid {lvl_color}; border-radius: 8px;'><strong>{t('current_tier')}</strong> <span style='color:{lvl_color}; font-weight:800;'>{lvl_icon} {lvl_name}</span></div>", unsafe_allow_html=True)
            
            st.markdown(f"<h3>{t('verified_certs')}</h3>", unsafe_allow_html=True)
            verified_subs =[s for s in st.session_state.submissions if s['user_id'] == 'u_me' and s['status'] == 'verified']
            if not verified_subs: st.info(t('no_certs'))
            else:
                for sub in verified_subs:
                    m = sub['mission']
                    skills = ", ".join(m['skills'])
                    lang = st.session_state.lang
                    cv_text = f"Demonstrated civic responsibility by dedicating {sub['hours']} verified hours to '{m['title']}'. Developed competencies in {skills}."
                    if lang == 'fr': cv_text = f"Responsabilité civique démontrée en dédiant {sub['hours']} heures vérifiées à '{m['title']}'. Compétences développées : {skills}."
                    if lang == 'ar': cv_text = f"إظهار المسؤولية المدنية من خلال تخصيص {sub['hours']} ساعة معتمدة في '{m['title']}'. تطوير كفاءات في {skills}."
                    
                    st.markdown(f"""
<div class="verified-cert">
<h2 style="margin-top:0; font-size: 20px;">{m['title']}</h2>
<p style="margin: 5px 0 15px 0; font-size: 13px; opacity: 0.9;">Verified: {sub.get('date', '')} • {sub['hours']} Hours</p>
<div><strong style="color:var(--accent);">{t('acquired_skills')}</strong> {skills}</div>
<div class="cert-cv-block"><strong style="color:#fff;">{t('cv_snippet')}</strong><br>"{cv_text}"</div>
</div>
                    """, unsafe_allow_html=True)

        with col_r:
            st.markdown(f"<h3>{t('top_contributors')}</h3>", unsafe_allow_html=True)
            st.markdown(f"""
<div class="top-contributor" style="margin-bottom: 20px;">
<h2 style="margin:0; font-size: 22px; color: var(--primary) !important;">{top_user['name']}</h2>
<p style="color: var(--accent); font-weight: bold; font-size: 14px; margin: 5px 0;">{get_level(top_user['points'])[2]} {get_level(top_user['points'])[0]}</p>
<div style="font-size: 18px; font-weight: 900; color: var(--primary);">{top_user['points']} <span style="font-size: 12px; color:#64748B;">PTS</span></div>
</div>
            """, unsafe_allow_html=True)
            for idx, u in enumerate(ranked_users[:5]):
                bg = "#F0F9FF" if u['is_me'] else "#FFFFFF"
                border = "border: 2px solid var(--accent);" if u['is_me'] else "border: 1px solid #F1F5F9;"
                st.markdown(f"""
<div class="leaderboard-row" style="background: {bg}; {border}">
<div style="display: flex; align-items: center; gap: 10px;">
<div class="rank-badge">#{idx+1}</div>
<div><h4 style="margin: 0; font-size: 13px;">{u['name']}</h4><div style="font-size: 11px; color: #64748B;">{get_level(u['points'])[2]} {get_level(u['points'])[0]}</div></div></div>
<div style="font-weight: 800; color: var(--primary); font-size: 13px;">{u['points']} PTS</div></div>
                """, unsafe_allow_html=True)
                
            st.markdown(f"<h3 style='margin-top: 30px;'>{t('achievements')}</h3>", unsafe_allow_html=True)
            achievements =[
                {"title": "First Step", "desc": "1 Mission", "icon": "🌱", "unlocked": me['missions'] >= 1},
                {"title": "Rising Star", "desc": "10+ Hours", "icon": "⭐", "unlocked": me['hours'] >= 10},
                {"title": "Community Hero", "desc": "50+ Hours", "icon": "🦸", "unlocked": me['hours'] >= 50},
                {"title": "Impact Leader", "desc": "100+ Hours", "icon": "👑", "unlocked": me['hours'] >= 100},
            ]
            ach_html = '<div style="display: grid; grid-template-columns: 1fr; gap: 10px;">'
            for ach in achievements:
                op = "1.0" if ach['unlocked'] else "0.4"
                bg = "#FFFFFF" if ach['unlocked'] else "#F1F5F9"
                ach_html += f"""
<div style="background:{bg}; padding:10px; border-radius:10px; border:1px solid #E2E8F0; opacity:{op}; display:flex; align-items:center; gap:10px;">
<div style="font-size:20px;">{ach['icon']}</div>
<div><h4 style="margin:0; font-size:13px;">{ach['title']}</h4><p style="margin:0; font-size:11px;">{ach['desc']}</p></div>
</div>
                """
            ach_html += '</div>'
            st.markdown(ach_html, unsafe_allow_html=True)

# ==========================================
# 6. DASHBOARD 2: NGO ADMIN
# ==========================================
def render_admin_dashboard():
    st.markdown(f"<p>{t('admin_subtitle')}</p>", unsafe_allow_html=True)
    tabs = st.tabs([t('tab_verify'), t('tab_missions'), t('tab_analytics')])
    
    # --- ADMIN TAB 1: VERIFICATIONS ---
    with tabs[0]:
        st.markdown(f"<h3>{t('pending_verifications')}</h3>", unsafe_allow_html=True)
        pending =[s for s in st.session_state.submissions if s['status'] == 'pending']
        if not pending:
            st.info(t('no_pending'))
        else:
            for sub in pending:
                user = next((u for u in st.session_state.users if u['id'] == sub['user_id']), None)
                uname = user['name'] if user else "Unknown User"
                with st.container():
                    st.markdown(f"""
<div class="saas-card" style="padding:15px; margin-bottom:10px;">
<div style="display:flex; justify-content:space-between;">
<div><h4 style="margin:0;">{uname}</h4><p style="margin:0;font-size:13px;">Mission: {sub['mission']['title']} (Impact: {sub['mission']['impact']})</p></div>
<span class="badge-status status-pending">Pending</span></div>
<div style="margin-top: 15px; background: #F8FAFC; padding: 10px; border-radius: 8px;">
<strong>{t('report_label')}</strong><br><span style="font-size: 14px;">"{sub['report']}"</span></div></div>
                    """, unsafe_allow_html=True)
                    
                    c1, c2, c3 = st.columns([2, 1, 1])
                    with c1: v_hours = st.number_input(t('verified_hours_label'), min_value=1, max_value=200, value=5, key=f"hrs_{sub['id']}")
                    with c2:
                        st.write("")
                        if st.button(t('verify_btn'), key=f"verify_{sub['id']}", use_container_width=True):
                            sub['status'] = 'verified'
                            sub['hours'] = v_hours # ADMIN SETS REAL HOURS
                            if user:
                                pts = calculate_points(v_hours, sub['mission']['impact'])
                                user['hours'] += v_hours
                                user['points'] += pts
                                user['missions'] += 1
                            st.session_state.total_hours_platform += v_hours
                            st.success("Verified successfully!")
                            time.sleep(1)
                            st.rerun()
                    with c3:
                        st.write("")
                        if st.button(t('reject_btn'), key=f"rej_{sub['id']}", use_container_width=True):
                            sub['status'] = 'rejected'
                            st.rerun()

    # --- ADMIN TAB 2: MANAGE MISSIONS ---
    with tabs[1]:
        c_add, c_view = st.columns([1, 2])
        with c_add:
            st.markdown(f"<h3>{t('add_mission')}</h3>", unsafe_allow_html=True)
            with st.form("add_mission_form"):
                new_title = st.text_input(t('m_title'))
                new_desc = st.text_area(t('m_desc'))
                new_skills = st.text_input(t('m_skills'))
                new_impact = st.selectbox(t('m_impact'), ["Low", "Medium", "High"])
                if st.form_submit_button(t('publish_btn')):
                    if new_title and new_desc and new_skills:
                        st.session_state.missions.append({"id": str(uuid.uuid4()), "title": new_title, "desc": new_desc, "skills":[s.strip() for s in new_skills.split(",")], "impact": new_impact})
                        st.rerun()

        with c_view:
            st.markdown(f"<h3>{t('active_missions')}</h3>", unsafe_allow_html=True)
            for m in st.session_state.missions:
                skills_html = "".join([f"<span class='skill-tag'>{s}</span>" for s in m['skills']])
                st.markdown(f"""
<div class="saas-card" style="padding:15px; margin-bottom:10px;">
<div style="display:flex; justify-content:space-between;">
<div><h4 style="margin:0;">{m['title']}</h4><p style="margin:5px 0; font-size:13px;">{m['desc']}</p><div>{skills_html}</div></div>
</div></div>
                """, unsafe_allow_html=True)
                if st.button(t('delete_btn'), key=f"del_{m['id']}"):
                    st.session_state.missions =[mis for mis in st.session_state.missions if mis['id'] != m['id']]
                    st.rerun()

    # --- ADMIN TAB 3: ANALYTICS ---
    with tabs[2]:
        st.markdown(f"<h3>{t('analytics_title')}</h3>", unsafe_allow_html=True)
        k1, k2, k3 = st.columns(3)
        k1.markdown(f'<div class="saas-card kpi-card"><h3>{st.session_state.total_hours_platform}</h3><p>{t("kpi_hours")}</p></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="saas-card kpi-card"><h3>{len(st.session_state.missions)}</h3><p>{t("kpi_missions")}</p></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="saas-card kpi-card"><h3>{len(st.session_state.users)}</h3><p>{t("kpi_vols")}</p></div>', unsafe_allow_html=True)
        
        st.write("---")
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            line_data = pd.DataFrame({"Month":["Oct", "Nov", "Dec", "Jan", "Feb"], "Hours":[150, 200, 230, 280, 320]}).set_index("Month")
            st.line_chart(line_data)
        with c_chart2:
            bar_data = pd.DataFrame({"Skill":["Environment", "Teamwork", "Communication", "Empathy"], "Demand":[15, 12, 10, 8]}).set_index("Skill")
            st.bar_chart(bar_data)

# ==========================================
# 7. MAIN HEADER & ROUTER (NO SIDEBAR)
# ==========================================
def main():
    init_state()
    inject_custom_css()
    load_ai()
    
    # ----------------------------------------
    # TOP HEADER (Logo + Title + Language)
    # ----------------------------------------
    col_logo, col_title, col_lang = st.columns([1, 4, 1])
    with col_logo:
        st.markdown('<img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTso3sLtlqhQAe47UCqvM9LY4ZYXxWjOgUdHw&s" width="90" style="border-radius:10px; margin-top:5px;">', unsafe_allow_html=True)
    with col_title:
        st.markdown("<h1 style='margin-bottom:0;'>Activist Hub</h1><p style='color: #4FD1C5; font-weight: bold; margin-top: -10px;'>WE LOVE SOUSSE</p>", unsafe_allow_html=True)
    with col_lang:
        LANGS =["en", "fr", "ar"]
        current_idx = LANGS.index(st.session_state.lang)
        new_lang = st.selectbox(
            t("lang_selector"), 
            options=LANGS, 
            index=current_idx,
            format_func=lambda x: {"en": "🇬🇧 English", "fr": "🇫🇷 Français", "ar": "🇹🇳 العربية"}[x],
            label_visibility="collapsed"
        )
        if new_lang != st.session_state.lang:
            st.session_state.lang = new_lang
            st.rerun()

    # ----------------------------------------
    # MAIN NAVIGATION (Prominent Toggle)
    # ----------------------------------------
    if 'nav' not in st.session_state: st.session_state.nav = t("nav_volunteer")
    
    # Render the radio button horizontally across the top
    selected_nav = st.radio(
        "Navigation",[t("nav_volunteer"), t("nav_admin")], 
        horizontal=True, 
        label_visibility="collapsed"
    )

    st.write("---")

    # ----------------------------------------
    # RENDER SELECTED DASHBOARD
    # ----------------------------------------
    if selected_nav == t("nav_volunteer"):
        render_volunteer_dashboard()
    else:
        render_admin_dashboard()

if __name__ == "__main__":
    main()