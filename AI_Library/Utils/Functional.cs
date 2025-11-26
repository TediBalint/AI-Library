using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Utils
{
	public static class Functional
	{
		public static Value Tanh(Value val) => val.Tanh();
		public static Value ReLU(Value val) => val.ReLU();
		public static List<Value> ReLU(List<Value> val)
		{
            List<Value> output = new List<Value>();
            foreach (Value v in val) output.Add(ReLU(v));
            return output;
        }
		public static Value Sigmoid(Value val) => val.Sigmoid();
		public static Value Identity(Value val) => val;
        
		public static List<Value> SoftMax(List<Value> values)
		{
			Value sum = 0;
			foreach (Value v in values) sum += v.Exp();
			List<Value> output = new List<Value>();
			foreach (Value item in values) output.Add(item.Exp() / sum);
			return output;
		}
        public static List<List<Value>> Matmul(List<List<Value>> a, List<List<Value>> b)
        {
            int n = a.Count;                 
            int m = a[0].Count;              
            int p = b[0].Count;              
			Debug.Assert(b.Count == m, $"Matrix dimension mismatch: A is {n}x{m}, but B is {b.Count}x{p}");
            List<List<Value>> result = new List<List<Value>>(n);
            for (int i = 0; i < n; i++)
            {
                List<Value> row = new List<Value>(p);
                for (int j = 0; j < p; j++)
                {
                    Value sum = new Value(0);
                    for (int k = 0; k < m; k++) sum += a[i][k] * b[k][j];
                    row.Add(sum);
                }
                result.Add(row);
            }

            return result;
        }
        public static List<Value> Add(this List<Value> a, List<Value> b)
        {
            Debug.Assert(a.Count == b.Count, $"Vector length mismatch: a has {a.Count} elements, b has {b.Count} elements");
            List<Value> result = new List<Value>(a.Count);

            for (int i = 0; i < a.Count; i++)
                result.Add(a[i] + b[i]);

            return result;
        }
        public static Value Dot(List<Value> a, List<Value> b)
        {
            Debug.Assert(a.Count == b.Count, "Vector dimension mismatch");
            Value sum = new Value(0);
            for (int i = 0; i < a.Count; i++)
                sum += a[i] * b[i];
            return sum;
        }
        public static Value CrossEntropyLoss(List<Value> probs, List<Value> target)
		{
			Value loss = 0;
			for (int i = 0; i < probs.Count; i++)
			{
				loss += target[i] * (-probs[i].Log());
			}
			return loss;
		}
		public static Value MSE(List<Value> preds, List<Value> target)
		{
			Value output = 0;
			for (int i = 0; i < preds.Count; i++)
				output += preds[i] - target[i] ^ 2;
			return output / preds.Count;
		}

		public static Value RMSE(List<Value> preds, List<Value> target)
		{
			Value output = 0;
			for (int i = 0; i < preds.Count; i++)
				output += preds[i] - target[i] ^ 2;
			return output; 
		}
		public static Value BCE(Value yPred, Value yTrue)
		{
			double eps = 1e-12;
			return -(yTrue * yPred.Log() + (1 - yTrue) * (1 - yPred).Log());
		}
	}
}
