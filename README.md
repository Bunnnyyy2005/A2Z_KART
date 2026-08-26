<div align="center">
  <br />
  <img src="https://img.icons8.com/nolan/96/artificial-intelligence.png" alt="AI Agent"/>
  <h1><b>A2ZKART: Autonomous E-Commerce Procurement Agent</b></h1>
  <p>An enterprise-grade B2B e-commerce platform driven by an autonomous AI agent, designed for seamless industrial procurement, real-time inventory management, and automated transaction processing.</p>

  <!-- Badges -->
  <p>
    <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/PostgreSQL-316192?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL" />
    <img src="https://img.shields.io/badge/Groq-8A2BE2?style=for-the-badge&logo=groq&logoColor=white" alt="Groq" />
    <img src="https://img.shields.io/badge/LangChain-121212?style=for-the-badge&logo=chainlink&logoColor=white" alt="LangChain" />
  </p>
  
  <p>
    <a href="https://a2zkart.streamlit.app" target="_blank">
      <img src="https://img.shields.io/badge/🌐_Live_Demo-Click_Here-success?style=for-the-badge" alt="Live Demo" />
    </a>
  </p>
</div>

---

## 📖 1. Project Brief & Architecture

A2Zkart replaces traditional, click-heavy e-commerce interfaces with an **Autonomous AI Agent**. Powered by large language models (`openai/gpt-oss-120b` via Groq) and orchestrated using **LangChain**, the agent natively handles the entire user journey—from natural language product discovery to placing orders and executing time-bound cancellations. 

The application utilizes a **Streamlit** frontend cached for sub-second UI responsiveness and is backed by a robust **PostgreSQL** cloud database for persistent transactional data. Strict domain limits are enforced via prompt engineering to ensure the agent operates exclusively within the procurement scope.

---

## ⚙️ 2. How to Clone & Run Locally

### Prerequisites
- **Python 3.9+**
- **Git**
- A **Groq API Key** (for the AI Agent)
- A **PostgreSQL Database URI** (e.g., from Neon.tech or Supabase)

### Step-by-Step Setup

**1. Clone the repository:**
```bash
git clone https://github.com/Bunnnyyy2005/A2Z_KART.git
cd A2Z_KART
```

**2. Create and activate a virtual environment:**
```bash
# For Windows
python -m venv venv
venv\Scripts\activate

# For Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Configure Environment Variables (Secrets):**
Create a directory named `.streamlit` in the root folder, and inside it, create a file named `secrets.toml`:
```toml
# .streamlit/secrets.toml
GROQ_API_KEY = "gsk_your_groq_api_key_here"
DATABASE_URL = "postgresql://user:password@host.region.aws.neon.tech/dbname"
```

**5. Launch the Application:**
```bash
streamlit run app_streamlit.py
```

---

## 🎯 3. Application Usage Guide

*Note: If testing the deployed Streamlit app, please "wake" the app if it has gone to sleep due to inactivity.*

### A. User Interface (For Industrial Procurement)

1. **Authentication:** 
   - Navigate to the platform and **Register/Log-in** with your details. (Press ENTER after filling out fields).
   - Upon initial registration, your digital vault is credited with starting funds.
2. **Product Discovery & Automated Cart:** 
   - Browse the trending items catalog. 
   - Select the desired quantity and click **"ADD-via-AI"**. This automatically pre-fills the AI chat-box with your intent.
3. **Agentic Checkout:**
   - The AI Agent (Hamza) will intercept the request and prompt for your password to authorize the transaction.
   - Enter your correct password in the chat to successfully place the order.
4. **Time-Bound Cancellations:**
   - Changed your mind? You have a strict **2-minute window** to cancel the order before it ships.
   - Simply tell the agent: *"I want to cancel my last order."*
   - Provide your password when prompted by the agent to execute the rollback.
5. **Wallet Management:** 
   - Your dynamic wallet balance is displayed in the top-right corner. 
   - Need more funds for testing? Click the **Recharge Vault** link at the top to simulate adding funds.
6. **Conversational Commerce:** 
   - You can bypass the UI entirely and chat directly with the agent (e.g., *"Place an order for 5 tons of TMT bars"* or *"What is the best structural steel under ₹50,000?"*). 
7. **Order Tracking:** 
   - View your real-time **Purchase Details** at the bottom of the interface. 
   - Click **LOG OUT** when finished.

### B. Administrator Control Panel (CRUD & Analytics)

To access the backend controls, use the following default credentials:
- **Email:** `admin.a2zkart@gmail.com`
- **Password:** `admin1234`

1. **Inventory Management (Create):** Use the `ADD_NEW_PRODUCT` dashboard to deploy new items to the store by defining Name, Image URL, Price, and Specifications.
2. **Catalog Refinement (Update):** Modify pricing, specifications, or images via the `EDIT_PRODUCT` dashboard.
3. **Deprecation (Delete):** Remove outdated stock utilizing the `DELETE_PRODUCT` dashboard.
4. **Platform Configuration:** Dynamically update the vault recharge link provided to users.
5. **Database & Analytics Observation:** Monitor system health and view raw data frames for User Details, Global Orders, Product Catalogs, and Total App Revenue. (Data can be exported as `.CSV` files).

---

## 🚀 4. Future Development & Scaling Scope

- **Microservices Architecture Migration:** Decouple the monolithic Streamlit application by building a dedicated backend using **FastAPI** (Python) and a modernized frontend utilizing **React.js** or **Next.js**.
- **Vector Search & RAG Integration:** Implement Retrieval-Augmented Generation (RAG) using Pinecone or Qdrant to allow the AI agent to search through thousands of complex industrial specifications or PDF technical datasheets instantly.
- **Enterprise Authentication:** Integrate OAuth2.0 and JWT (JSON Web Tokens) for robust session management, replacing the current token/cookie structure.
- **Real-World Payment Gateways:** Transition the simulated wallet logic to live transactional APIs using Stripe or Razorpay Webhooks.
- **Advanced Agentic Tools:** Equip the LangChain agent with additional tools for real-time delivery tracking integrations, invoice generation, and predictive restock alerts via email.

<br/>
<div align="center">
  <p>Engineered with ❤️ for the Future of Commerce</p>
</div>
