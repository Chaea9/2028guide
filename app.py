import os
import time
import chromadb
from google import genai
from google.genai import types
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import streamlit as st

# 1. 페이지 설정
st.set_page_config(
    page_title="2028 대입 개편 맞춤형 AI 플랫폼", page_icon="🎓", layout="centered"
)

# 2. Gemini API 키 설정 (Streamlit Secrets 또는 환경변수/로컬 입력)
if "GOOGLE_API_KEY" in st.secrets:
    api_key = st.secrets["GOOGLE_API_KEY"]
elif os.environ.get("GOOGLE_API_KEY"):
    api_key = os.environ["GOOGLE_API_KEY"]
else:
    api_key = "AIzaSy..."  # 로컬 테스트 시 본인의 Gemini API 키 입력

client = genai.Client(api_key=api_key)

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"

# 3. 상단 타이틀 및 탭 구성
st.title("🎓 2028 대입 개편 맞춤형 AI 플랫폼")
st.caption("스마트폰과 태블릿에서 설치 없이 바로 접속하여 이용하는 입시 도우미")

tab_chat, tab_calc, tab_dict = st.tabs(
    ["💬 AI 입시 상담", "📊 5→9등급 환산", "📖 2028 대입 용어 단어장"]
)

# --- [탭 1: AI 입시 상담 (RAG 챗봇)] ---
with tab_chat:
    st.info(
        "💡 서울대, 연세대, 고려대 2028학년도 입학전형 시행계획 PDF를 바탕으로"
        ' 답변합니다. 문서에 없는 내용은 "제공된 입시 문서에 없는'
        ' 정보입니다."라고 답변합니다.'
    )

    @st.cache_resource(show_spinner="서·연·고 입시 PDF를 분석하고 벡터 DB를 구축하는 중...")
    def load_vectorstore(current_api_key: str):
        pdf_files = ["서울대.pdf", "연세대.pdf", "고려대.pdf"]
        docs = []
        for file in pdf_files:
            if os.path.exists(file):
                loader = PyPDFLoader(file)
                docs.extend(loader.load())

        if not docs:
            return None

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600, chunk_overlap=100
        )
        splits = text_splitter.split_documents(docs)

        chroma_client = chromadb.Client()
        collection = chroma_client.get_or_create_collection(name="univ_2028_gemini")

        texts = [d.page_content for d in splits]
        metadatas = [d.metadata for d in splits]
        ids = [f"doc_{i}" for i in range(len(texts))]

        local_client = genai.Client(api_key=current_api_key)
        batch_size = 15
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]

            response = local_client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch_texts,
            )
            embeddings = [e.values for e in response.embeddings]

            collection.add(
                documents=batch_texts,
                metadatas=batch_metadatas,
                ids=batch_ids,
                embeddings=embeddings,
            )

            if i + batch_size < len(texts):
                time.sleep(5)

        return collection

    collection = load_vectorstore(api_key)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_query := st.chat_input(
        "궁금한 입시 내용을 물어보세요 (예: 고려대 2028 전형 특징은?)"
    ):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if collection is None:
                response_text = (
                    "⚠️ '서울대.pdf', '연세대.pdf', '고려대.pdf' 파일이 폴더에 없습니다."
                    " 파일을 업로드해 주세요!"
                )
                st.markdown(response_text)
            else:
                with st.spinner("서·연·고 입시 문서를 분석하는 중..."):
                    q_response = client.models.embed_content(
                        model=EMBEDDING_MODEL,
                        contents=user_query,
                    )
                    q_embedding = q_response.embeddings[0].values

                    results = collection.query(
                        query_embeddings=[q_embedding],
                        n_results=3,
                    )

                    retrieved_docs = (
                        results["documents"][0] if results.get("documents") else []
                    )
                    retrieved_metas = (
                        results["metadatas"][0] if results.get("metadatas") else []
                    )

                    context = "\n\n".join(retrieved_docs)

                    system_instruction = (
                        "당신은 2028학년도 대입 제도 개편안과 서·연·고 입시 전형을 완벽하게"
                        " 이해하고 있는 입시 전문 AI입니다.\n"
                        "반드시 제공된 [참고 문서 내용]에 근거해서만 답변하세요.\n"
                        "문서에 없는 내용은 절대로 추측하거나 지어내지 말고, 정확히"
                        " '제공된 입시 문서에 없는 정보입니다.'라고만 답하세요.\n"
                        "답변할 때는 학생의 눈높이에 맞춰 명확하고 이해하기 쉽게"
                        " 설명하세요."
                    )

                    prompt = f"[참고 문서 내용]\n{context}\n\n[사용자 질문]\n{user_query}"

                    chat_response = client.models.generate_content(
                        model=CHAT_MODEL,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.0,
                        ),
                    )
                    response_text = (
                        chat_response.text or "제공된 입시 문서에 없는 정보입니다."
                    )

                    if (
                        "제공된 입시 문서에 없는 정보입니다." not in response_text
                        and retrieved_metas
                    ):
                        sources = []
                        for meta in retrieved_metas:
                            source_name = os.path.basename(meta.get("source", "PDF"))
                            page_no = meta.get("page", 0) + 1
                            label = f"{source_name} ({page_no}페이지)"
                            if label not in sources:
                                sources.append(label)
                        if sources:
                            response_text += (
                                f"\n\n---\n📄 **참고 출처:** {', '.join(sources)}"
                            )

                st.markdown(response_text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response_text}
                )

# --- [탭 2: 5등급 ➔ 9등급 환산 계산기] ---
with tab_calc:
    st.subheader("📊 5등급제 ➔ 9등급제 환산 계산기")
    st.write(
        "2009년생부터 적용되는 새로운 고교 내신 5등급제 성적을 입력하면 기존"
        " 9등급제 기준 대략적인 위치를 환산해 드립니다."
    )

    grade_input = st.number_input(
        "나의 5등급제 내신 등급 입력",
        min_value=1.0,
        max_value=5.0,
        step=0.1,
        value=1.5,
    )
    if st.button("환산하기"):
        estimated_9 = (grade_input - 1) * (8 / 4) + 1
        st.success(
            f"입력하신 5등급제 **{grade_input}등급**은 기존 9등급제 환산 시"
            f" 대략 **약 {estimated_9:.1f}등급** 수준에 해당합니다."
        )

# --- [탭 3: 2028 대입 핵심 용어 단어장] ---
with tab_dict:
    st.subheader("📖 2028 대입 핵심 용어 단어장")
    st.write(
        "학생들이 자주 쓰지만 헷갈려하는 필수 입시 용어들을 정리했습니다."
    )

    search_term = st.text_input(
        "🔍 단어 검색", placeholder="검색할 용어를 입력하세요..."
    )

    terms = [
        (
            "수시모집",
            (
                "학생부교과, 학생부종합, 논술 등 다양한 전형을 통해 9월경에"
                " 원서를 접수하고 대학에 지원하는 제도입니다."
            ),
        ),
        (
            "정시모집",
            (
                "11월에 치러지는 대학수학능력시험(수능) 성적을 중심으로 12월 말부터"
                " 원서를 접수하여 선발하는 전형입니다."
            ),
        ),
        (
            "논술전형",
            (
                "대학별로 출제하는 논술 고사 성적과 학생부(교과 등)를 반영하여"
                " 선발하는 수시 전형입니다."
            ),
        ),
        (
            "학생부종합전형 (학종)",
            (
                "학교생활기록부(교과 및 세특, 진로활동, 동아리 등)를 바탕으로"
                " 학생의 역량을 정성적으로 평가하여 뽑는 전형입니다."
            ),
        ),
        (
            "수능 최저학력기준 (최저)",
            (
                "수시 전형에서 최종 합격하기 위해 반드시 충족해야 하는 수능 성적의"
                " 최소 커트라인 조건입니다."
            ),
        ),
        (
            "학생부교과전형 (교과)",
            (
                "학교생활기록부의 교과 성적(내신)을 정량적으로 평가하여 주로"
                " 선발하는 수시 전형입니다."
            ),
        ),
        (
            "고교 내신 5등급제",
            (
                "2028 대입부터 적용되며, 기존 9등급제(상위 4% 1등급 등)가 상위"
                " 10% 1등급, 34% 2등급 등으로 개편되는 상대평가 제도입니다."
            ),
        ),
        (
            "통합형 수능",
            (
                "선택과목 없이 공통 과목 중심으로 수능 시험을 치러 수험생 간의"
                " 유불리를 줄이고 교육 정상화를 도모하는 체제입니다."
            ),
        ),
        (
            "성취평가제 (진로/융합선택)",
            (
                "점수가 아니라 학생의 성취도(A, B, C, D, E)를 평가하는 제도로,"
                " 2028 대입에서도 비중 있게 다뤄집니다."
            ),
        ),
        (
            "입학전형시행계획",
            (
                "대학교들이 대입 개편 방향에 맞춰 고등학교 2학년 때 미리 발표하는"
                " 해당 학년도 입시 가이드라인 공식 문서입니다."
            ),
        ),
        (
            "정시 지원 시뮬레이션 / 내신 반영비율",
            (
                "모집단위별로 수능·교과·서류·면접 등 각 전형 요소가 몇"
                " 퍼센트(%) 반영되는지 나타낸 기준입니다."
            ),
        ),
    ]

    for title, desc in terms:
        if not search_term or search_term.lower() in title.lower():
            with st.expander(f"📌 {title}"):
                st.write(desc)