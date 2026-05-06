"""
Streamlit app for the Human-Centric GA recommender.

Sidebar: choose dataset path and `user_id`. Run GA and inspect
recommended product sets and fitness evolution. The UI includes a
short "Research Context" citing the Nature Portfolio 2026 article and
explains how the GA mimics natural selection to balance user history
and discovery.
"""
import streamlit as st
import pandas as pd
import os
from data_loader import load_data, get_user_ids
from ga_engine import GAEngine


st.set_page_config(page_title='Human-Centric GA Recommender', layout='wide')


def main():
    st.title('Human-Centric AI Recommendation — GA (Nature 2026 inspired)')

    st.sidebar.header('Configuration')
    dataset_dir = st.sidebar.text_input('Dataset folder', value=os.path.join('.', 'dataset'))
    data = load_data(dataset_dir)

    users_df = data.get('users', pd.DataFrame())
    products_df = data.get('products', pd.DataFrame())
    ratings_df = data.get('ratings', pd.DataFrame())
    behavior_df = data.get('behavior', pd.DataFrame())

    user_ids = get_user_ids(users_df, ratings_df)
    if not user_ids:
        st.sidebar.error('No user ids found. Check dataset files in: ' + dataset_dir)
        return

    user_id = st.sidebar.selectbox('Select user_id', user_ids)
    st.sidebar.markdown('GA params')
    rec_size = st.sidebar.slider('Recommendations per individual', 5, 10, 5)
    pop_size = st.sidebar.number_input('Population size', min_value=10, max_value=500, value=80)
    generations = st.sidebar.number_input('Generations', min_value=5, max_value=500, value=40)

    st.sidebar.markdown('### Research Context')
    st.sidebar.caption('Understanding human-centric AI in digital markets — Nature Portfolio, 2026.')

    st.header('Research Context')
    st.markdown(
        """
        **Understanding human-centric AI in digital markets** (Nature Portfolio, 2026) argues that
        recommender systems should jointly optimise historical alignment (user satisfaction) and
        discovery (diversity) to avoid filter bubbles while maximising engagement. The Genetic
        Algorithm implemented here uses a population of recommendation sets and evolves them
        via selection, crossover and mutation. A discovery-aware mutation introduces category
        diversity inspired by bio-evolutionary mechanisms.
        """
    )

    run_button = st.button('Run GA')

    if run_button:
        placeholder = st.empty()
        with placeholder.container():
            st.info('Running GA — this may take a few seconds depending on dataset size.')

        ga = GAEngine(
            products_df=products_df,
            ratings_df=ratings_df,
            behavior_df=behavior_df,
            population_size=int(pop_size),
            rec_size=int(rec_size),
        )

        best, stats = ga.run(user_id=user_id, generations=int(generations))

        # show results
        st.subheader('Top Recommended Set')
        if not best:
            st.warning('No recommendations produced (check product catalog).')
        else:
            # show product details for each recommended product id
            if not products_df.empty and 'product_id' in products_df.columns:
                prod_rows = products_df[products_df['product_id'].isin(best)].copy()
                # keep ordering consistent with 'best'
                prod_rows['__order'] = prod_rows['product_id'].apply(lambda x: best.index(x) if x in best else 999)
                prod_rows = prod_rows.sort_values('__order')
                prod_rows = prod_rows.drop(columns=['__order'])
                st.table(prod_rows)
            else:
                st.write(best)

        st.subheader('GA Metrics')
        if stats and 'best_fitness' in stats:
            st.line_chart(pd.DataFrame({'best_fitness': stats['best_fitness'], 'avg_fitness': stats['avg_fitness']}))

        placeholder.empty()


if __name__ == '__main__':
    main()
