"""Root launcher delegating to app/app.py for `streamlit run app.py` compatibility."""

from app.app import main

if __name__ == "__main__":
    main()
