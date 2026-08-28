import streamlit as st 

st.title('How to use this Project ')
st.write('Hello everyone, as you see my project. You can clone it then used it as you want. To clone it here is the steps. ')

st.header('Requirements ')
st.write('   - Python')
st.write('   - Git')
st.write('   - Streamlit and other libraries')

st.header('How to clone it')

st.subheader('For Linux Users')
st.write('Install git if not installed')
st.write('Run Commands given in a terminal')
st.write("   - Ubuntu/Debian : ")
st.code('Sudo apt install git')
st.write('   - Fedora/RHEL : ')
st.code('sudo dnf install git')
st.write('Now clone the project by running following command in terminal : ')
st.code("git clone https://github.com/hemanta-kandel/Solar-Energy-Analysis-Project")


st.subheader('For Mac Users')
st.write('Install git if not installed')
st.write('Press cmd + space type: Terminal then press Enter. Run all these commands')
st.code('git --version')
st.write('Above command shows is in your system git is install if not it ask for then type yes and hit Enter')
st.write('After installing Run the given command : ')
st.code('git clone https://github.com/hemanta-kandel/Solar-Energy-Analysis-Project')

st.subheader('For Window Users')
st.write('Install git if not installed from this link [https://www.google.com/url?sa=t&source=web&rct=j&url=https%3A%2F%2Fgit-scm.com%2Finstall%2Fwindows&ved=0CAAQ6vwSahcKEwi4qIqT2cKWAxUAAAAAHQAAAAAQHQ&opi=89978449]')
st.write('Extract it and install.')
st.code('git clone https://github.com/hemanta-kandel/Solar-Energy-Analysis-Project')

st.write("That's all set now you can work on this project")
