import nltk
import os
import sys

def download_nltk_data():
    """Download all required NLTK data with error handling"""
    
    print("🔧 Setting up NLTK data for AI PDF Summarizer...")
    print("=" * 60)
    
    required_data = [
        ('punkt_tab', 'Punkt Sentence Tokenizer (New)'),
        ('punkt', 'Punkt Sentence Tokenizer (Legacy)'),
        ('stopwords', 'Stopwords Corpus'),
        ('averaged_perceptron_tagger', 'POS Tagger'),
        ('wordnet', 'WordNet'),
    ]
    
    downloaded = []
    failed = []
    
    for data_name, description in required_data:
        try:
            print(f"📦 Downloading {description}...")
            nltk.download(data_name, quiet=False)
            downloaded.append(data_name)
            print(f"✅ {description} - Success")
        except Exception as e:
            failed.append((data_name, str(e)))
            print(f"❌ {description} - Failed: {e}")
    
    print("\n" + "=" * 60)
    print("📊 SUMMARY:")
    print(f"✅ Successfully downloaded: {len(downloaded)} items")
    
    if downloaded:
        for item in downloaded:
            print(f"   • {item}")
    
    if failed:
        print(f"❌ Failed downloads: {len(failed)} items")
        for item, error in failed:
            print(f"   • {item}: {error}")
    
    print("=" * 60)
    
    
    print("\n🧪 Testing sentence tokenization...")
    try:
        from nltk.tokenize import sent_tokenize
        test_text = "This is a test sentence. This is another sentence for testing purposes."
        sentences = sent_tokenize(test_text)
        print(f"✅ Tokenization test passed! Found {len(sentences)} sentences.")
        return True
    except Exception as e:
        print(f"❌ Tokenization test failed: {e}")
        return False

def check_nltk_data():
    """Check what NLTK data is currently available"""
    print("\n🔍 Checking existing NLTK data...")
    
    try:
        
        try:
            nltk.data.find('tokenizers/punkt_tab')
            print("✅ punkt_tab found")
        except LookupError:
            print("❌ punkt_tab not found")
        
        try:
            nltk.data.find('tokenizers/punkt')
            print("✅ punkt found")
        except LookupError:
            print("❌ punkt not found")
        
        other_data = ['corpora/stopwords', 'taggers/averaged_perceptron_tagger', 'corpora/wordnet']
        for data_path in other_data:
            try:
                nltk.data.find(data_path)
                print(f"✅ {data_path.split('/')[-1]} found")
            except LookupError:
                print(f"❌ {data_path.split('/')[-1]} not found")
                
    except Exception as e:
        print(f"Error checking NLTK data: {e}")

if __name__ == "__main__":
    print("🚀 AI PDF Summarizer - NLTK Setup")
    print("This script will download all required NLTK datasets")
    print("=" * 60)
    
    
    check_nltk_data()
    
    
    response = input("\n📥 Download missing NLTK data? (y/n): ").lower().strip()
    
    if response in ['y', 'yes']:
        success = download_nltk_data()
        
        if success:
            print("\n🎉 Setup completed successfully!")
            print("You can now run your AI PDF Summarizer app!")
            print("\nNext steps:")
            print("1. Run: python app.py")
            print("2. Open: http://localhost:5000")
        else:
            print("\n⚠️  Setup completed with some errors.")
            print("The app might still work with fallback methods.")
            
    else:
        print("Setup cancelled. You can run this script later if needed.")
    
    input("\nPress Enter to exit...")