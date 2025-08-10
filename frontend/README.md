# AI Domain Name Generator - Frontend

A beautiful, modern web interface for the AI Domain Name Generator.

## 🚀 Features

- **Modern UI**: Clean, responsive design with gradient backgrounds
- **Real-time Generation**: Connect to your trained AI model via API
- **Interactive Results**: Copy domain names with one click
- **Status Monitoring**: Real-time API health checks
- **Mobile Responsive**: Works perfectly on all devices
- **Error Handling**: User-friendly error messages and validation

## 🎨 Design Features

- **Gradient Backgrounds**: Beautiful purple-blue gradients
- **Card-based Layout**: Clean suggestion cards with hover effects
- **Loading Animations**: Smooth spinners and transitions
- **Icon Integration**: Font Awesome icons throughout
- **Typography**: Modern Inter font family

## 🛠️ Usage

### Prerequisites
- Your API server must be running on `http://localhost:8000`
- Your trained model must be loaded

### Starting the Frontend

1. **Using the setup script:**
   ```bash
   python setup.py frontend
   ```

2. **Direct method:**
   ```bash
   python serve_frontend.py
   ```

3. **Manual method:**
   ```bash
   cd frontend
   python -m http.server 3000
   ```

### Accessing the Frontend

Open your browser and go to: `http://localhost:3000`

## 📱 How to Use

1. **Enter Business Description**: Describe your business in the text area
2. **Set Number of Suggestions**: Choose how many domains to generate (1-10)
3. **Generate**: Click the "Generate Domains" button
4. **View Results**: See AI-generated domain suggestions with confidence scores
5. **Copy Domains**: Click the copy button to copy any domain to clipboard

## 🔧 Configuration

The frontend connects to your API at `http://localhost:8000`. To change this:

1. Edit `frontend/index.html`
2. Find the line: `const API_BASE_URL = 'http://localhost:8000';`
3. Change to your desired API URL

## 🎯 Example Usage

1. **Tech Startup**: "AI-powered chatbot platform for customer service"
2. **Coffee Shop**: "Organic coffee shop in downtown area"
3. **Fashion Store**: "Sustainable clothing boutique for eco-conscious consumers"
4. **Tutoring**: "Online mathematics tutoring platform for students"

## 🛡️ Safety Features

- **Content Filtering**: Inappropriate requests are automatically blocked
- **Error Handling**: Graceful handling of API errors and timeouts
- **Validation**: Input validation for business descriptions

## 📊 API Integration

The frontend integrates with your FastAPI backend:

- **Health Check**: `/health` - API status monitoring
- **Domain Generation**: `/generate` - Generate domain suggestions
- **Validation**: `/validate` - Validate business descriptions

## 🎨 Customization

### Colors
The main color scheme uses:
- Primary: `#667eea` (Blue)
- Secondary: `#764ba2` (Purple)
- Success: `#28a745` (Green)
- Error: `#dc3545` (Red)

### Styling
All styles are in the `<style>` section of `index.html` for easy modification.

## 🚀 Deployment

This frontend can be easily deployed to:
- **GitHub Pages**: Static hosting
- **Netlify**: Drag and drop deployment
- **Vercel**: Automatic deployment from Git
- **AWS S3**: Static website hosting

## 📝 Browser Support

- Chrome 60+
- Firefox 55+
- Safari 12+
- Edge 79+

## 🔍 Troubleshooting

### Frontend won't load
- Check if the server is running on port 3000
- Ensure no other service is using port 3000

### API connection failed
- Verify your API server is running on port 8000
- Check if your trained model is loaded
- Ensure CORS is properly configured

### No suggestions generated
- Try a different business description
- Check the API logs for errors
- Verify the model is properly trained

## 🎉 Success!

Your frontend is now ready to showcase your AI domain name generator! The beautiful interface will impress users and demonstrate the power of your fine-tuned model.
