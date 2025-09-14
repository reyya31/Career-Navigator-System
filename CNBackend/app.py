# Setup - Update imports
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_mysqldb import MySQL
from flask_bcrypt import Bcrypt
import MySQLdb.cursors
import pickle
import numpy as np
from collections import Counter
from naive_bayes_scratch import NaiveBayesScratch, tokenize, load_and_preprocess_data  # Import your functions
import pandas as pd
import json
import re
import math
from datetime import timedelta
import traceback

# 2. GLOBAL VARIABLES FOR THE MODEL
class_priors_log = None
token_likelihoods_log = None
vocab = None
classes = None
vocab_size = None

# Stopwords list
STOPWORDS = {
    "a","an","the","and","or","if","in","on","of","for","to","from","is","are","was","were",
    "be","been","being","it","its","this","that","these","those","as","at","by","with","but",
    "about","into","over","after","before","while","so","no","not","too","very","can","cannot",
    "we","you","your","yours","our","ours","they","them","their","theirs","he","she","his","her",
    "i","me","my","mine","do","does","did","doing","have","has","had","having","will","would",
    "should","could","may","might","also","than","then","there","here","up","down","out",
    "just","like"
}

# 3. TEXT PREPROCESSING FUNCTION
def tokenize(text):
    text = text.lower()
    text = re.sub(r"http\S+|www.\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    tokens = re.findall(r"[a-z]+", text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

# 4. MODEL LOADING FUNCTION
def load_naive_bayes_model():
    global class_priors_log, token_likelihoods_log, vocab, classes, vocab_size
    
    try:
        with open("naive_bayes_model.json", "r") as f:
            loaded_model = json.load(f)
        
        class_priors_log = loaded_model["class_priors_log"]
        token_likelihoods_log = loaded_model["likelihoods_log"]
        vocab = loaded_model["vocab"]
        classes = loaded_model["classes"]
        vocab_size = loaded_model["vocab_size"]
        
        print("DEBUG: Naive Bayes model loaded successfully from JSON")
        print("DEBUG: Vocabulary size:", vocab_size)
        print("DEBUG: Classes:", classes)
        
    except Exception as e:
        print(f"DEBUG: Error loading Naive Bayes model from JSON: {e}")
        # Initialize with fallback values
        classes = ['Web Developer', 'Data Analyst', 'Software Developer', 'UI/UX Designer']

# 5. PREDICTION FUNCTIONS
def predict_career(text):
    """Predict career based on text input using the JSON model"""
    if class_priors_log is None or token_likelihoods_log is None:
        return get_fallback_prediction()
    
    tokens = tokenize(text)
    scores = {}

    for cls in class_priors_log:
        scores[cls] = class_priors_log[cls]

        for token in tokens:
            if token in vocab:
                word_index = vocab[token]
                scores[cls] += token_likelihoods_log[cls][word_index]
            else:
                # Handle unknown words with smoothing
                scores[cls] += math.log(1e-6)

    return max(scores, key=scores.get)

def predict_career_proba(text):
    """Get probability scores for all career classes"""
    if class_priors_log is None or token_likelihoods_log is None:
        return get_fallback_probabilities()
    
    tokens = tokenize(text)
    scores = {}
    total = 0.0

    for cls in class_priors_log:
        scores[cls] = class_priors_log[cls]

        for token in tokens:
            if token in vocab:
                word_index = vocab[token]
                scores[cls] += token_likelihoods_log[cls][word_index]
            else:
                scores[cls] += math.log(1e-6)
        
        # Convert from log space to probability
        scores[cls] = math.exp(scores[cls])
        total += scores[cls]
    
    # Normalize probabilities
    if total > 0:
        for cls in scores:
            scores[cls] /= total
    
    return scores

# 6. MAIN PREDICTION GENERATION FUNCTION
def generate_career_predictions(user_data):
    """
    Generate career predictions based on user data using JSON model
    """
    try:
        # Extract and normalize user inputs
        user_skills = [skill.lower().strip() for skill in user_data.get('skills', []) if skill.strip()]
        user_interests = [interest.lower().strip() for interest in user_data.get('interests', []) if interest.strip()]
        user_subjects = [subject.lower().strip() for subject in user_data.get('subjects', []) if subject.strip()]
        
        print("DEBUG: Processed skills:", user_skills)
        print("DEBUG: Processed interests:", user_interests)
        print("DEBUG: Processed subjects:", user_subjects)
        
        # Combine all features
        user_text = ' '.join(user_skills + user_interests + user_subjects)
        print("DEBUG: Final combined text:", user_text)
        
        # Get probability predictions
        if class_priors_log is not None and token_likelihoods_log is not None:
            print("DEBUG: Using JSON model for predictions")
            
            proba_predictions = predict_career_proba(user_text)
            print("DEBUG: Raw probabilities from model:", proba_predictions)
            
            # Convert to sorted list of predictions
            predictions = []
            for career, probability in proba_predictions.items():
                if probability > 0.001:  # Include predictions with >0.1% probability
                    # Convert probability to percentage (0-100 scale)
                    match_percentage = round(probability * 100, 1)
                    
                    predictions.append({
                        "name": career,
                        "match": match_percentage,
                        "description": get_career_description(career),
                        "skills": get_top_skills_for_career(career, user_skills),
                        "salary": get_career_salary(career),
                        "work_env": get_work_environment(career),
                        "learning": get_learning_path(career),
                        "team": get_team_dynamics(career),
                        "raw_probability": probability  # Keep for debugging
                    })
            
            # Sort by match percentage (highest first)
            predictions.sort(key=lambda x: x["match"], reverse=True)
            
            print("DEBUG: Final predictions with percentages:")
            for pred in predictions:
                print(f"  {pred['name']}: {pred['match']}% (raw: {pred['raw_probability']:.6f})")
            
            return predictions[:5]  # Return top 5 predictions
            
    except Exception as e:
        print(f"DEBUG: Error generating predictions: {e}")
        traceback.print_exc()
    
    # Fallback if anything fails
    return get_fallback_predictions(user_data)
            
    

# 7. FALLBACK FUNCTIONS
def get_fallback_prediction():
    return "Software Developer"

def get_fallback_probabilities():
    return {
        "Software Developer": 0.4,
        "Data Analyst": 0.3,
        "Web Developer": 0.2,
        "UI/UX Designer": 0.1
    }

def get_fallback_predictions(user_data):
    """Fallback predictions when model is not available"""
    return [
        {
            "name": "Software Developer",
            "match": 85,
            "description": "Develops software applications and systems",
            "skills": ["Programming", "Problem Solving", "Algorithms"],
            "salary": "$70,000 - $120,000",
            "work_env": "Office/Remote, Collaborative",
            "learning": "Computer Science degree, Coding bootcamps",
            "team": "Works in agile development teams"
        },
        {
            "name": "Data Analyst",
            "match": 75,
            "description": "Analyzes data to extract insights and support decision-making",
            "skills": ["Data Analysis", "Statistics", "SQL"],
            "salary": "$60,000 - $100,000",
            "work_env": "Office/Remote, Data-driven environment",
            "learning": "Statistics, Data Science courses",
            "team": "Works with business stakeholders"
        }
    ]

# 8. CAREER DESCRIPTION FUNCTIONS
def get_career_description(career):
    descriptions = {
        "Web Developer": "Designs and develops websites and web applications",
        "Data Analyst": "Analyzes data to extract insights and support decision-making",
        "Software Developer": "Develops software applications and systems",
        "UI/UX Designer": "Designs user interfaces and experiences for digital products"
    }
    return descriptions.get(career, "Professional in this field")

def get_top_skills_for_career(career, user_skills):
    career_skills = {
        "Web Developer": ["HTML", "CSS", "JavaScript", "React", "Node.js"],
        "Data Analyst": ["Python", "SQL", "Excel", "Data Visualization", "Statistics"],
        "Software Developer": ["Java", "Python", "C++", "Algorithms", "Problem Solving"],
        "UI/UX Designer": ["Figma", "Adobe XD", "User Research", "Wireframing", "Prototyping"]
    }
    return career_skills.get(career, ["Relevant technical skills"])

def get_career_salary(career):
    salaries = {
        "Web Developer": "Rs.60,000 - Rs.110,000",
        "Data Analyst": "Rs.55,000 - Rs.95,000",
        "Software Developer": "Rs.70,000 - Rs.120,000",
        "UI/UX Designer": "Rs.65,000 - Rs.100,000"
    }
    return salaries.get(career, "Rs.50,000 - Rs.90,000")

def get_work_environment(career):
    environments = {
        "Web Developer": "Office/Remote, Fast-paced tech environment",
        "Data Analyst": "Office/Remote, Data-driven decision making",
        "Software Developer": "Office/Remote, Collaborative teams",
        "UI/UX Designer": "Creative studio/Remote, User-centered design focus"
    }
    return environments.get(career, "Professional work environment")

def get_learning_path(career):
    paths = {
        "Web Developer": "Computer Science degree or coding bootcamp, portfolio projects",
        "Data Analyst": "Statistics/Data Science degree, SQL and Python courses",
        "Software Developer": "Computer Science degree, algorithms and data structures",
        "UI/UX Designer": "Design degree, UX certification, portfolio development"
    }
    return paths.get(career, "Relevant education and continuous learning")

def get_team_dynamics(career):
    dynamics = {
        "Web Developer": "Works in agile teams with designers and product managers",
        "Data Analyst": "Collaborates with business stakeholders and data engineers",
        "Software Developer": "Works in development teams using agile methodologies",
        "UI/UX Designer": "Collaborates with developers, product managers, and users"
    }
    return dynamics.get(career, "Team collaboration and communication")

# 9. LOAD THE MODEL WHEN APP STARTS
load_naive_bayes_model()

# 10. FLASK APP SETUP

app = Flask(__name__)
app.secret_key = '3f5e1a14f2f94d88a7457b29f861d4fc'  
app.permanent_session_lifetime = timedelta(days=7)
# MySQL configurations 
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'pass123'
app.config['MYSQL_DB'] = 'career_navigator'

mysql = MySQL(app)
bcrypt = Bcrypt(app)

# 11. FLASK ROUTES

@app.route('/')
def homepage():
    return render_template('homepage.html') 

# Route for signup
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        fullname = request.form.get('fullname')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        semester = request.form.get('semester')

        print("DEBUG form values:")
        print("Fullname:", fullname)
        print("Email:", email)
        print("Semester:", semester)

        # Basic validation
        if password != confirm_password:
            flash('Passwords do not match!', 'danger')
            return redirect(url_for('signup'))

        # Hash password
        pw_hash = bcrypt.generate_password_hash(password).decode('utf-8')

        try:
            cursor = mysql.connection.cursor()
            cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
            existing_user = cursor.fetchone()

            if existing_user:
                flash("Email already registered.", "warning")
                return redirect(url_for('login'))

            cursor.execute(
                "INSERT INTO users (fullname, email, password, semester) VALUES (%s, %s, %s, %s)",
                (fullname, email, pw_hash, semester)
            )
            mysql.connection.commit()
            flash("Registered successfully!", "success")
            return redirect(url_for('login'))

        except Exception as e:
            print("DB ERROR:", e)
            flash("Something went wrong with the database.", "danger")

        finally:
            cursor.close()

    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        try:
            cursor = mysql.connection.cursor()
            cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
            user = cursor.fetchone()
        except Exception as e:
            print("Login DB ERROR:", e)
            flash("Database error occurred. Please try again later.", "danger")
            return redirect(url_for('login'))
        finally:
            cursor.close()

        if user:
            stored_password_hash = user[2]  
            if bcrypt.check_password_hash(stored_password_hash, password):
               
                session.permanent = True  
                session['user_id'] = user[4]
                session['user_name'] = user[0]
                session['logged_in'] = True 
                flash(f'Welcome back, {user[0]}!', 'success')
                return redirect(url_for('homepage'))
            else:
                flash('Incorrect password.', 'danger')
        else:
            flash('Email not found.', 'danger')

        return redirect(url_for('login'))

    return render_template('login.html')

# Logout Route
@app.route("/logout")
def logout():
    session.clear()  
    flash("You have been logged out.", "info")
    print("DEBUG: User logged out, session cleared.")
    return redirect(url_for("login"))



@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    cursor = None  
    
    if request.method == 'POST':
        # Get form data
        name = request.form.get('name')
        age = request.form.get('age')
        email = request.form.get('email')
        semester = request.form.get('semester')
        interests = request.form.getlist('interests')
        skills = request.form.getlist('skills')
        subjects = request.form.getlist('subjects')
        notes = request.form.get('notes')

        # Store user data in session
        session['user_data'] = {
            'name': name,
            'age': age,
            'email': email,
            'semester': semester,
            'interests': interests,
            'skills': skills,
            'subjects': subjects,
            'notes': notes
        }
        session['user_email'] = email  

      
        user_id = session.get('user_id')  
        if 'user_id' not in session:
         flash("Please login to fill the career form.", "warning")
         return redirect(url_for('login'))


        # Save form data to MySQL
        try:
            cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
            cursor.execute("""
                INSERT INTO career_forms 
                ( name, age, email, semester, interests, skills, subjects, notes,userid)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                 name, age, email, semester,
                ', '.join(interests), 
                ', '.join(skills), 
                ', '.join(subjects),
                notes,
                user_id

            ))
            mysql.connection.commit()
            flash("Your form was submitted successfully!", "success")
        except Exception as e:
            print("Recommend form DB error:", e)
            flash("There was a problem saving your data.", "danger")
        finally:
            if cursor:
                cursor.close()

        return redirect(url_for('career_results'))

    return render_template('recommend.html', predictions=[])


@app.route('/career_results')
def career_results():
    # Get user data from session
    user_data = session.get('user_data', {})
    
    print("=" * 50)
    print("DEBUG: Career Results Route Called")
    print("DEBUG: User data from session:", user_data)
    print("DEBUG: Model loaded:", class_priors_log is not None)
    print("DEBUG: Vocabulary loaded:", vocab is not None)
    print("DEBUG: Classes:", classes)
    
    if not user_data:
        # Try to get from database using email
        user_email = session.get('user_email')
        cursor = None  # Initialize cursor to None
        
        if user_email:
            try:
                cursor = mysql.connection.cursor()
                cursor.execute("""
                    SELECT * FROM career_forms 
                    WHERE email = %s 
                    ORDER BY created_at DESC 
                    LIMIT 1
                """, (user_email,))
                user_data_db = cursor.fetchone()
                cursor.close()
                
                if user_data_db:
                    user_data = {
                        'name': user_data_db[1],
                        'age': user_data_db[2],
                        'email': user_data_db[3],
                        'semester': user_data_db[4],
                        'interests': user_data_db[5].split(', ') if user_data_db[5] else [],
                        'skills': user_data_db[6].split(', ') if user_data_db[6] else [],
                        'subjects': user_data_db[7].split(', ') if user_data_db[7] else [],
                        'notes': user_data_db[8]
                    }
                    session['user_data'] = user_data
            except Exception as e:
                print("DEBUG: Error fetching from database:", e)
            finally:
                # Only close cursor if it was successfully created
                if cursor:
                    cursor.close()
    
    if not user_data:
        print("DEBUG: No user data found, redirecting to recommend")
        flash("Please complete the assessment first.", "warning")
        return redirect(url_for('recommend'))
    
    # Generate predictions using the JSON model
    predictions = generate_career_predictions(user_data)
    
    print("DEBUG: Number of predictions:", len(predictions))
    print("DEBUG: Predictions sample:", predictions[0] if predictions else "None")

    if predictions:
       session['predicted_career'] = predictions[0]['name']   # assuming predictions is a list of dicts
    else:
        session['predicted_career'] = None
    
    return render_template(
    'career_results.html',
    user_data=user_data,
    predictions=predictions
)


# Profile
@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    
    query = """
    SELECT u.fullname, u.email, u.semester, c.age, c.interests, c.skills, c.subjects, c.notes
    FROM users u
    JOIN career_forms c ON u.id = c.userid
    WHERE u.id = %s
    ORDER BY c.created_at DESC
    LIMIT 1;
    """
    cursor.execute(query, (user_id,))
    user_data = cursor.fetchone()
    
    predicted_career = session.get('predicted_career', 'UI/UX Designer')  
    
    return render_template('profile.html', user=user_data, career_key=predicted_career)



# 12. RUN THE APPLICATION
if __name__ == '__main__':
    app.run(debug=True)