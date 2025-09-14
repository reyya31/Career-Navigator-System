document.addEventListener('DOMContentLoaded', function() {
    // Toggle password visibility
    document.querySelectorAll('.toggle-password').forEach(button => {
        button.addEventListener('click', function() {
            const input = this.parentElement.querySelector('input');
            const icon = this.querySelector('i');
            
            if (input.type === 'password') {
                input.type = 'text';
                icon.classList.replace('ri-eye-line', 'ri-eye-off-line');
            } else {
                input.type = 'password';
                icon.classList.replace('ri-eye-off-line', 'ri-eye-line');
            }
        });
    });

    // Password strength indicator (for signup page)
    const passwordInput = document.getElementById('password');
    if (passwordInput) {
        passwordInput.addEventListener('input', function() {
            const strengthBars = document.querySelectorAll('.strength-bar');
            const strengthText = document.querySelector('.strength-text');
            const password = this.value;
            
            // Reset
            strengthBars.forEach(bar => {
                bar.style.backgroundColor = '';
                bar.style.width = '25%';
            });
            
            if (password.length === 0) {
                strengthText.textContent = 'Password strength';
                return;
            }
            
            // Very simple strength calculation
            let strength = 0;
            if (password.length > 5) strength++;
            if (password.length > 8) strength++;
            if (/[A-Z]/.test(password)) strength++;
            if (/[0-9]/.test(password)) strength++;
            if (/[^A-Za-z0-9]/.test(password)) strength++;
            
            strength = Math.min(strength, 4); 
            strengthText.textContent = ['Weak', 'Fair', 'Good', 'Strong', 'Very Strong'][strength];
            
            for (let i = 0; i < strengthBars.length; i++) {
                if (i < strength) {
                    strengthBars[i].style.backgroundColor = 
                        strength < 2 ? 'var(--error-color)' : 
                        strength < 4 ? 'orange' : 'var(--success-color)';
                    strengthBars[i].style.width = (25 * (i + 1)) + '%';
                }
            }
        });
    }

    // Form validation
    document.querySelectorAll('.auth-form').forEach(form => {
        form.addEventListener('submit', function(e) {
            e.preventDefault();
            let isValid = true;
            const requiredInputs = this.querySelectorAll('input[required], select[required]');
            
            requiredInputs.forEach(input => {
                if (!input.value.trim()) {
                    input.classList.add('input-error');
                    isValid = false;
                    
                    // Add error message if not exists
                    if (!input.nextElementSibling || !input.nextElementSibling.classList.contains('error-message')) {
                        const error = document.createElement('div');
                        error.className = 'error-message';
                        error.textContent = 'This field is required';
                        input.parentNode.insertBefore(error, input.nextSibling);
                    }
                } else {
                    input.classList.remove('input-error');
                    const error = input.nextElementSibling;
                    if (error && error.classList.contains('error-message')) {
                        error.remove();
                    }
                }
            });
            
            // Check password match (for signup)
            const password = this.querySelector('#password');
            const confirmPassword = this.querySelector('#confirm-password');
            
            if (password && confirmPassword && password.value !== confirmPassword.value) {
                confirmPassword.classList.add('input-error');
                isValid = false;
                
                if (!confirmPassword.nextElementSibling || !confirmPassword.nextElementSibling.classList.contains('error-message')) {
                    const error = document.createElement('div');
                    error.className = 'error-message';
                    error.textContent = 'Passwords do not match';
                    confirmPassword.parentNode.insertBefore(error, confirmPassword.nextSibling);
                }
            }
            
            if (isValid) {
                const success = document.createElement('div');
                success.className = 'success-message';
                success.textContent = this.id === 'signup-form' ? 
                    'Account created successfully!' : 'Login successful!';
                
                const submitButton = this.querySelector('button[type="submit"]');
                this.insertBefore(success, submitButton.nextSibling);
            
            }
        });
    });
});