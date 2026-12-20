const fs = require('fs');

// const http = require('http');
// const server = http.createServer((req, res) => {
//   res.write('Hello from HTTP server!');
//   res.end();
// });
// server.listen(3000);

// const fs = require('fs');
// fs.writeFile('example.txt', 'Hello World!', err => {
//   if (err) throw err;
//   console.log('File written!');
// });

// const fs = require('fs');
// const data = fs.readFileSync('file.txt', 'utf8');
// console.log(data);  // Next line runs only after file is read

// const fs = require('fs');
// fs.readFile('file.txt', 'utf8', (err, data) => {
//   if (err) throw err;
//   console.log(data);  // Runs later when file is read
// });
// console.log('File read started...');  // Runs immediately

// fs.appendFile('log.txt', '\nNew log entry', err => {
//   if (err) throw err;
//   console.log('Data appended!');
// });

// fs.unlink('test.txt', err => {
//   if (err) throw err;
//   console.log('File deleted!');
// });


// fs.mkdir('new-folder', err => {
//   if (err) throw err;
//   console.log('Directory created!');
// });

// fs.rmdir('new-folder', err => {
//   if (err) throw err;
//   console.log('Directory removed!');
// });




// if (fs.existsSync('./test.txt')) {
//   console.log('File exists!');
// }


// const path = require('path');
// const filePath = path.join(__dirname, 'folder', 'file.txt');
// console.log(filePath);

// const fullPath = path.join('folder', 'subfolder', 'file.txt');
// console.log(fullPath); 

// const filename = path.basename('/home/user/file.txt');
// console.log(filename);  // file.txt


// const fullPath2 = path.resolve('folder', 'file.txt');
// console.log(fullPath); 

// const dir = path.dirname('/home/user/file.txt');
// console.log(dir);  // /home/user

// const url = require('url');
// const address = 'http://localhost:8080/index.html?year=2025&month=July';
// const q = url.parse(address, true);
// console.log(q.query.month);  

// Output: July


// const os = require('os');
// console.log(`Free memory: ${os.freemem()}`);
// console.log(`OS Platform: ${os.platform()}`);


// const EventEmitter = require('events');
// const emitter = new EventEmitter();

// emitter.on('greet', () => {
//   console.log('Hello, event triggered!');
// });

// emitter.emit('greet');





// setTimeout(() => {
//   console.log('Executed after 2 seconds');
// }, 2000);



// math.js
// function add(a, b) {
//   return a + b;
// }
// function subtract(a, b) {
//   return a - b;
// }

// module.exports = { add, subtract };

// // app.js
// const math = require('./math');
// console.log(math.add(5, 3));       // Output: 8
// console.log(math.subtract(9, 4));  // Output: 5



// const express = require('express');
// const app = express();

// app.get('/', (req, res) => res.send('Hello from Express!'));

// app.listen(3000, () => console.log('Server running on port 3000'));

