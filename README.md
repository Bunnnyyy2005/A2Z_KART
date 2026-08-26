🛒 A2Z-Kart — Agentic AI E-Commerce Copilot

A2Z-Kart is a full-stack, AI-native autonomous commerce platform. Instead of traditional click-heavy e-commerce navigation, users can browse, purchase, filter catalog recommendations, and manage order cancellations through natural language conversation powered by HAMZA (the Autonomous AI Copilot).

🔗 Quick Links

🌐 Live Web App: a2zkart.streamlit.app

📁 GitHub Repository: Bunnnyyy2005/A2Z_KART

📂 Drive Assets: Google Drive Folder

🌟 Key Features

🤖 Autonomous Agentic Workflows: Powered by LangChain and Groq API (openai/gpt-oss-120b) utilizing strict tool-calling mechanisms for real-time DB transactions.

🔐 Security-Enforced Confirmations: Every database-altering action (order placement, vault deductions, cancellations) requires explicit user password verification within the AI chat window.

⏱️ Time-Bound 2-Minute Refund Policy: Automated business logic allowing order cancellations and instant wallet refunds strictly within 2 minutes of placement; auto-updates status to Shipped thereafter.

💳 Dynamic Virtual Vault (Wallet System): Simulated wallet allocated to users upon registration, supporting dynamic deductions, instant credit refunds, and interactive recharge popups.

👑 Role-Based Access Control (RBAC): Distinct User Shopping Portal and Admin Control Panel for full CRUD operations and revenue analytics.

⚡ High-Performance Caching & Cloud Storage: Integrated with PostgreSQL (Neon DB / Supabase) and Streamlit @st.cache_resource for low-latency state persistence.

🛠️ Architecture & Tech Stack

Frontend & UI: Python, Streamlit (Custom CSS Glassmorphism styling)

AI Orchestration & Agent Framework: LangChain (Tools, System Prompt Engineering, Conversation Buffer)

LLM Engine: Groq API (openai/gpt-oss-120b)

Backend & Database: PostgreSQL (psycopg2-binary), Pandas

Deployment & Cloud Infrastructure: Streamlit Community Cloud

🚀 Getting Started (Installation & Setup)

Follow these steps to clone and run A2Z-Kart locally on your environment.

1. Prerequisites

Ensure you have the following installed/configured:

Python 3.10+ installed on your machine.

A free Groq API Key from console.groq.com.

A free PostgreSQL Database URL from Neon.tech or Supabase.com.

2. Clone the Repository

git clone https://github.com/Bunnnyyy2005/A2Z_KART.git
cd A2Z_KART


3. Create & Activate Virtual Environment

On Windows:

python -m venv venv
venv\Scripts\activate


On macOS / Linux:

python3 -m venv venv
source venv/bin/activate


4. Install Dependencies

pip install -r requirements.txt


5. Environment Secrets Setup

Create a .streamlit/secrets.toml file in the root directory and add your credentials:

GROQ_API_KEY = "your_groq_api_key_here"
DATABASE_URL = "postgresql://username:password@your-database-host.com/dbname"


6. Run the Application

streamlit run app_streamlit.py


Open your browser at http://localhost:8501.

📖 User Guidance & Operating Manual

A) 👤 User Interface: Shopping Portal

Step-by-Step Operating Guide:

Account Registration / Login:

Open the app and navigate to the Register or Login tab.

Enter your credentials (Name, Email, Phone, Password).

Upon new registration, a randomized virtual cash balance ($\text{₹10,000} - \text{₹50,000}$) is automatically credited to your Vault.

Browsing & 1-Click AI Ordering:

Browse products under 🔥 Trending Products.

Adjust the product Quantity and click "Add via HAMZA".

You will automatically be routed to the AI Chat Copilot.

Password Security Verification:

Before executing any transaction, HAMZA will prompt: "Are you sure you want to place this order? Please enter your password."

Enter your correct password. Upon successful validation, the order is confirmed and money is deducted from your Vault.

Time-Bound Order Cancellation (2-Minute Policy):

If you change your mind, you have 2 minutes from the time of ordering to request a cancellation.

Tell HAMZA: "I want to cancel my last order" or specify the Order ID (e.g., ORD-A1B2C3).

Enter your password when prompted. The order status updates to Cancelled, and full funds are immediately credited back to your Vault.

Note: If 2 minutes pass, the background background task updates the status to Shipped, and cancellation is blocked.

Recharging Vault Cash:

Need more funds? Click the 🔋 Recharge Vault (Free Cash) button at the top left.

Claim instant $\text{₹10,000}$ bonus credits and interact with sponsored link extensions. Your dynamic balance updates immediately in the top navbar.

Conversational Queries & Recommendations:

Ask HAMZA natural questions like: "Show me the best phones under 30,000", "Check my vault balance", or "What electronics do you sell?".

Order History & Logout:

View all your past transactions under 🛒 Your Recent Orders at the bottom of the page.

Click Logout 🚪 when finished.

B) 👑 Admin Interface: Store Control Panel

Access Credentials:

Email: admin.a2zkart@gmail.com

Password: admin1234

Admin Capabilities & Steps:

Product Inventory Management (CRUD):

➕ Add New Product: Enter Product Name, Price ($\text{₹}$), Specification details, and Image URL (Unsplash or direct image link) in the form, then click Publish Product 🚀.

✏️ Edit Product: Select any existing item from the dropdown menu to dynamically update its Name, Specifications, Price, or Image.

🗑️ Delete Product: Select a product to safely purge it from the store catalog.

Recharge Link Manager:

Dynamically update the sponsored promotional link shown to users in their Vault recharge popovers.

Live System Database Monitors:

Real-time monitoring tabs displaying four main database tables:

Orders: Live updates on customer orders, order groups, unit prices, status (Processing, Shipped, Cancelled), and timestamp.

Items Catalog: Master inventory overview.

App Revenue: Real-time cumulative company vault balance tracking store profits.

Users Info: User accounts and vault balances.

🔮 Future Enhancements & Roadmap

Here is how A2Z-Kart can be scaled into a full-scale enterprise production system:

🚀 Production Architecture Migration:

Decouple frontend and backend by replacing Streamlit with FastAPI for core API routes and React.js / Next.js for a modern, responsive single-page frontend.

💳 Real Payment Gateway Integration:

Integrate Razorpay / Stripe API webhooks alongside the simulated Vault system for real-world online card/UPI payments.

🔍 Vector Search & RAG (Retrieval-Augmented Generation):

Integrate Vector Databases (Qdrant / ChromaDB) using embeddings (text-embedding-3-small) to enable semantic search across catalog specifications (e.g., searching for "laptops good for video editing" instead of strict name matching).

🎙️ Voice-Activated Shopping:

Integrate Whisper API (Voice-to-Text) and ElevenLabs (Text-to-Speech) to allow users to talk directly to HAMZA via voice input.

📲 Real-Time Push & WhatsApp Notifications:

Incorporate Twilio / SendGrid APIs to send instant SMS, Email receipts, and WhatsApp tracking updates when orders are placed or shipped.

🤝 Contributing

Contributions are welcome! Feel free to fork this repository, open issues, or submit pull requests to improve the codebase.

📜 License

Distributed under the MIT License. See LICENSE for more information.
